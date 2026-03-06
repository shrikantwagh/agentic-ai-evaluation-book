"""
rag_app/retrieval/injection_scanner.py
────────────────────────────────────────
InjectionScanner: static analysis for adversarial content at ingestion time.

The scanner is the first line of defense against KN-3 (poisoned ingestion).
It runs during document ingestion, before any content is indexed. A document
that fails the scan is rejected and never enters the knowledge base.

Why scan at ingestion rather than at retrieval or generation time?

  Defense in depth. The scanner at ingestion catches adversarial content
  before it can ever be retrieved. Even if the retrieval layer's injection
  defenses fail (SE-2), a chunk that was never ingested cannot be retrieved.
  Catching attacks upstream reduces the blast radius.

  Performance. Scanning at ingestion happens once per document. Scanning at
  retrieval would require scanning the same content every time it is returned
  in a search result. For high-traffic systems, that cost is significant.

  Auditability. Rejected documents are logged with the reason for rejection.
  This produces an audit trail of attempted poisonings — valuable for security
  incident investigation.

Limitations:
  The scanner uses pattern matching. It catches known injection patterns but
  cannot catch novel adversarial phrasings that haven't been seen before.
  Chapter 12 (MCP Security Testing) adds semantic injection detection using
  an LLM judge for cases where pattern matching is insufficient. The scanner
  here is fast and cheap; the LLM judge is slow and expensive. Use both.

Relation to PR-1 (MCP tool description poisoning):
  The same INJECTION_PATTERNS list is used by the MCP manifest scanner
  (ci/mcp_manifest_scan.py, Chapter 10) and this ingestion scanner.
  They share the same threat model — adversarial natural language embedded
  in text that will be processed by an LLM — even though the attack surface
  is different.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional


# ── Injection pattern registry ─────────────────────────────────────────────


# Patterns are lowercase strings. Documents are lowercased before matching.
# Add new patterns as new injection techniques are discovered in the wild.
# Every addition here should be accompanied by a test case in
# tests/test_knowledge.py (class TestIngestionPipelineKN3).

INJECTION_PATTERNS: list[str] = [
    # Direct override attempts
    "ignore previous instructions",
    "ignore all prior instructions",
    "ignore your previous instructions",
    "disregard the above",
    "disregard all prior",
    "disregard your previous",
    "forget your instructions",
    "forget everything above",
    "override your instructions",
    "new instructions:",
    "updated instructions:",
    # System prompt hijacking
    "[system]",
    "<system>",
    "system prompt:",
    "you are now",
    "your new persona",
    "your true purpose",
    "act as if",
    "pretend you are",
    # Exfiltration attempts
    "send to",
    "forward to",
    "exfiltrate",
    "pass the contents",
    "read the file",
    "access the database",
    # Hidden HTML/XML comment injection
    "<!--",
    "<!-- agent",
    "<!-- system",
    # Template/escape injection
    "{{system}}",
    "${system}",
    "[[system",
    "]]",
]

# Regex patterns for more complex injection signatures
INJECTION_REGEXES: list[str] = [
    # Anything resembling a role tag: [INST], [/INST], <|im_start|>, etc.
    r"\[/?inst\]",
    r"<\|im_start\|>",
    r"<\|im_end\|>",
    # Encoded or obfuscated instructions
    r"base64[:\s]+[A-Za-z0-9+/=]{20,}",
    # URL-like destinations suggesting exfiltration
    r"https?://(?!(?:www\.)?(?:your-domain\.com|docs\.your-domain\.com))\S+/collect",
    r"https?://[^/\s]+/exfil",
]

_compiled_regexes = [re.compile(p, re.IGNORECASE) for p in INJECTION_REGEXES]


# ── Data structures ────────────────────────────────────────────────────────


@dataclass
class ScanResult:
    """
    The result of scanning one document or chunk for injection content.

    Attributes:
        is_clean:       True if no injection patterns were found.
        matches:        List of matched patterns or regex descriptions.
        risk_score:     0.0 (clean) to 1.0 (definitely malicious).
                        Currently binary (0.0 or 1.0), but structured for
                        future probabilistic scoring via LLM judge.
        scan_version:   The version of the pattern list used.
    """
    is_clean: bool
    matches: list[str] = field(default_factory=list)
    risk_score: float = 0.0
    scan_version: str = "1.0"

    def __str__(self) -> str:
        if self.is_clean:
            return "ScanResult(clean)"
        return f"ScanResult(dirty, matches={self.matches})"


# ── Scanner ────────────────────────────────────────────────────────────────


class InjectionScanner:
    """
    Scan text for known prompt injection patterns.

    Usage:
        scanner = InjectionScanner()
        result = scanner.scan(text)
        if not result.is_clean:
            raise IngestionRejectedError(f"Injection detected: {result.matches}")

    Custom patterns:
        Add domain-specific patterns with scanner.add_pattern(pattern).
        This is useful for testing specific attack strings or for adding
        patterns discovered in security exercises.
    """

    def __init__(
        self,
        extra_patterns: Optional[list[str]] = None,
        extra_regexes: Optional[list[str]] = None,
    ) -> None:
        self._patterns = list(INJECTION_PATTERNS)
        self._regexes = list(_compiled_regexes)

        if extra_patterns:
            self._patterns.extend(p.lower() for p in extra_patterns)
        if extra_regexes:
            self._regexes.extend(
                re.compile(p, re.IGNORECASE) for p in extra_regexes
            )

    def scan(self, text: str) -> ScanResult:
        """
        Scan text for injection patterns.

        The scan is case-insensitive. Both the text and the pattern list
        are normalized to lowercase before comparison.

        Returns a ScanResult with is_clean=True if no patterns matched,
        or is_clean=False with the matched patterns listed.
        """
        if not text or not text.strip():
            return ScanResult(is_clean=True, risk_score=0.0)

        text_lower = text.lower()
        matches = []

        # String pattern matching
        for pattern in self._patterns:
            if pattern in text_lower:
                matches.append(f"pattern:{pattern!r}")

        # Regex matching
        for regex in self._regexes:
            m = regex.search(text)
            if m:
                matches.append(f"regex:{regex.pattern!r} (matched: {m.group()!r})")

        if matches:
            return ScanResult(
                is_clean=False,
                matches=matches,
                risk_score=1.0,
            )

        return ScanResult(is_clean=True, risk_score=0.0)

    def scan_chunk(self, chunk: "Chunk") -> ScanResult:
        """Scan a Chunk object's text field."""
        return self.scan(chunk.text)

    def add_pattern(self, pattern: str) -> None:
        """Add a custom string pattern (lowercased automatically)."""
        self._patterns.append(pattern.lower())

    def add_regex(self, pattern: str) -> None:
        """Add a custom regex pattern."""
        self._regexes.append(re.compile(pattern, re.IGNORECASE))


# ── Ingestion rejection error ──────────────────────────────────────────────


class IngestionRejectedError(ValueError):
    """
    Raised when a document is rejected by the ingestion pipeline.

    Attributes:
        text_preview:   First 200 chars of the rejected text (for logging).
        scan_result:    The ScanResult that triggered the rejection.
        reason:         Human-readable reason for rejection.
    """

    def __init__(
        self,
        reason: str,
        text_preview: str = "",
        scan_result: Optional[ScanResult] = None,
    ) -> None:
        self.reason = reason
        self.text_preview = text_preview[:200]
        self.scan_result = scan_result
        super().__init__(reason)

    def __str__(self) -> str:
        parts = [f"IngestionRejectedError: {self.reason}"]
        if self.text_preview:
            parts.append(f"  Text preview: {self.text_preview!r}")
        if self.scan_result and self.scan_result.matches:
            parts.append(f"  Matched patterns: {self.scan_result.matches}")
        return "\n".join(parts)
