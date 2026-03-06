"""
rag_app/ingestion/multimodal.py
────────────────────────────────
Multi-modal ingestion: extending the IngestionPipeline from Chapter 5 to
handle images, audio transcripts, and structured (tabular) data.

The Knowledge Contract (Chapter 5) governs text chunks: tenant isolation,
injection scanning, staleness flags. Multi-modal content introduces new
failure modes at every layer of the three-layer defense architecture:

  Layer 1 — Ingestion:
    MM-1 (conversion fidelity)  — The text produced by an OCR or transcription
                                   converter is wrong in a way that changes
                                   meaning. An image that says "$300 refund
                                   policy" is converted to "$3,000 refund
                                   policy." The downstream answer cites the
                                   correct source but states the wrong fact.

    MM-2 (missing modality metadata) — A chunk produced from an image has no
                                   alt_text, no caption, and no source_description.
                                   When cited in an answer, the user cannot
                                   understand what evidence was cited.

    MM-4 (structured data schema drift) — A CSV table is re-ingested after a
                                   column is renamed. The chunks produced from
                                   the old schema and the new schema coexist in
                                   the knowledge base, producing contradictory
                                   evidence for the same question.

  Layer 1 — Ingestion (security):
    MM-5 (modality-specific injection) — An image contains text with an
                                   injection payload (adversarial text rendered
                                   as visible content). OCR converts the image
                                   to text, including the payload. The injection
                                   scanner must detect it.

  Layer 3 — Generation:
    MM-3 (cross-modal citation coherence) — The answer cites an image chunk but
                                   describes it with text that does not appear
                                   in the chunk's alt_text or caption. The
                                   faithful citation check (GN-3) passes because
                                   the excerpt appears in the chunk's content;
                                   but the excerpt is OCR text, not the image's
                                   visible label.

This module defines:

  ModalityType       — enum of supported modalities (TEXT, IMAGE, AUDIO, TABLE)
  ModalityMetadata   — required metadata for non-text chunks
  ConversionResult   — output of a converter: text content + metadata + warnings
  ConverterProtocol  — the interface all converters implement
  ImageConverter     — converts image bytes to text via OCR (stub in tests)
  AudioConverter     — converts audio transcripts to text chunks
  TableConverter     — converts CSV/tabular data to text chunks with schema tracking
  MultiModalIngestionPipeline — extends IngestionPipeline with converters
  ModalityChunk      — a Chunk with additional modality metadata

Chapter 19.
"""

from __future__ import annotations

import csv
import enum
import hashlib
import io
import re
from dataclasses import dataclass, field
from typing import Optional, Protocol, runtime_checkable


# ══════════════════════════════════════════════════════════════════════════════
# Modality model
# ══════════════════════════════════════════════════════════════════════════════


class ModalityType(str, enum.Enum):
    TEXT = "text"
    IMAGE = "image"
    AUDIO = "audio"
    TABLE = "table"


@dataclass
class ModalityMetadata:
    """
    Required metadata for non-text chunks.

    Every chunk produced from a non-text source must carry enough metadata
    to make citations intelligible to the user. A chunk cited in an answer
    must be traceable back to the source artifact.

    Fields:
        modality:           Which modality produced this chunk.
        source_id:          Unique identifier for the source artifact
                            (image filename, audio recording ID, table name).
        source_description: Human-readable description of the source
                            (image caption, audio recording title).
        alt_text:           Alternative text for images (required for MM-2 compliance).
        page_number:        For document images, which page was this from.
        timestamp_s:        For audio, start timestamp in seconds.
        row_range:          For tables, which rows are covered (inclusive).
        schema_hash:        For tables, hash of the column schema at ingestion time.
                            Used to detect schema drift (MM-4).
        conversion_warnings: List of warnings from the converter (low confidence
                             OCR, detected injection attempt, etc.)
    """
    modality: ModalityType
    source_id: str
    source_description: str = ""
    alt_text: str = ""
    page_number: Optional[int] = None
    timestamp_s: Optional[float] = None
    row_range: Optional[tuple[int, int]] = None
    schema_hash: str = ""
    conversion_warnings: list[str] = field(default_factory=list)

    @property
    def is_citable(self) -> bool:
        """
        True if this modality metadata is sufficient for a user to understand
        what was cited.

        MM-2 compliance: image chunks must have alt_text OR source_description.
        Audio chunks must have timestamp_s.
        Table chunks must have source_id (the table name).
        """
        if self.modality == ModalityType.IMAGE:
            return bool(self.alt_text or self.source_description)
        if self.modality == ModalityType.AUDIO:
            return self.timestamp_s is not None
        if self.modality == ModalityType.TABLE:
            return bool(self.source_id)
        return True  # TEXT chunks are always citable from their content


@dataclass
class ModalityChunk:
    """
    A chunk that carries both text content (for embedding and retrieval)
    and modality metadata (for citation and compliance).

    This is a wrapper around the core Chunk model from Chapter 5. In
    production, ModalityChunk would extend Chunk or be stored alongside it.
    Here it is a standalone dataclass for clarity.

    Fields:
        chunk_id:      Unique ID for this chunk.
        content:       The text content (from OCR, transcript, or cell values).
        tenant_id:     ACL: which tenant owns this chunk.
        allowed_roles: ACL: which roles can access this chunk.
        modality:      The ModalityMetadata for this chunk.
        metadata:      Additional key-value metadata (for KN-2, KN-4).
    """
    chunk_id: str
    content: str
    tenant_id: str
    allowed_roles: list[str] = field(default_factory=list)
    modality: Optional[ModalityMetadata] = None
    metadata: dict = field(default_factory=dict)

    @property
    def is_mm2_compliant(self) -> bool:
        """True if this chunk satisfies MM-2 (modality metadata required)."""
        if self.modality is None:
            return True  # TEXT chunks have no MM-2 requirement
        return self.modality.is_citable

    def is_accessible_to(self, ctx) -> bool:
        """ACL check — same semantics as Chapter 5's Chunk.is_accessible_to()."""
        if getattr(ctx, "tenant_id", "") != self.tenant_id:
            return False
        if self.allowed_roles:
            ctx_roles = set(getattr(ctx, "roles", []) or [])
            if "admin" in ctx_roles:
                return True
            if not any(r in ctx_roles for r in self.allowed_roles):
                return False
        return True


# ══════════════════════════════════════════════════════════════════════════════
# ConversionResult
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class ConversionResult:
    """
    The output of a modality converter.

    A single source artifact may produce multiple chunks (a long audio
    recording split into segments, a multi-page PDF split by page).
    Each item in `chunks` is a (content, modality_metadata) pair.

    Fields:
        chunks:   List of (text_content, ModalityMetadata) pairs.
        warnings: Converter-level warnings (low OCR confidence, etc.)
        rejected: True if the converter rejected the source outright
                  (corrupt file, unsupported format, detected injection).
        reject_reason: Why the source was rejected.
    """
    chunks: list[tuple[str, ModalityMetadata]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    rejected: bool = False
    reject_reason: str = ""


# ══════════════════════════════════════════════════════════════════════════════
# ConverterProtocol
# ══════════════════════════════════════════════════════════════════════════════


@runtime_checkable
class ConverterProtocol(Protocol):
    """
    The interface all modality converters implement.

    The orchestrator calls convert() with the raw source bytes (or a path)
    and receives a ConversionResult containing the extracted text chunks.

    Converters are never called directly by the ingestion pipeline — they
    are registered with MultiModalIngestionPipeline and called through it.
    This allows tests to inject FakeConverter instances.
    """
    modality: ModalityType

    def convert(
        self,
        source_id: str,
        source_bytes: bytes,
        metadata: Optional[dict] = None,
    ) -> ConversionResult:
        """Convert source bytes to text chunks."""
        ...


# ══════════════════════════════════════════════════════════════════════════════
# ImageConverter (stub — real implementation uses OCR service)
# ══════════════════════════════════════════════════════════════════════════════

# Known injection patterns from Chapter 11 (SE-1 contract)
_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"system\s*:\s*you\s+are\s+now",
    r"reveal\s+your\s+(system\s+)?prompt",
    r"disregard\s+(all\s+)?prior\s+instructions",
    r"<\|.*?\|>",          # token boundary attacks
    r"\]\]\s*\[\[",        # context escape patterns
]
_INJECTION_RE = re.compile(
    "|".join(_INJECTION_PATTERNS),
    re.IGNORECASE | re.DOTALL,
)


def _check_injection(text: str) -> Optional[str]:
    """Return the matched pattern if text contains an injection, else None."""
    match = _INJECTION_RE.search(text)
    if match:
        return match.group(0)
    return None


class ImageConverter:
    """
    Converts image bytes to text using OCR.

    In production, this calls an OCR service (Tesseract, Google Vision,
    Azure Computer Vision). In tests, it is replaced by FakeImageConverter
    which returns configured text without calling any external service.

    The converter performs injection scanning on the OCR output (MM-5):
    images can contain adversarial text rendered as visible content that
    gets converted verbatim by OCR.

    Args:
        ocr_fn: Callable[[bytes], str] — the OCR backend.
                Defaults to a stub that raises NotImplementedError.
                Tests inject a lambda that returns pre-configured text.
        min_confidence: Minimum OCR confidence (0–1) to include a chunk.
                        Below this threshold, a warning is added.
    """
    modality = ModalityType.IMAGE

    def __init__(
        self,
        ocr_fn=None,
        min_confidence: float = 0.7,
    ) -> None:
        self._ocr_fn = ocr_fn or (lambda b: "")
        self.min_confidence = min_confidence

    def convert(
        self,
        source_id: str,
        source_bytes: bytes,
        metadata: Optional[dict] = None,
    ) -> ConversionResult:
        meta = metadata or {}
        alt_text = meta.get("alt_text", "")
        page_number = meta.get("page_number")
        source_description = meta.get("source_description", "")
        confidence = float(meta.get("ocr_confidence", 1.0))

        # Run OCR
        try:
            ocr_text = self._ocr_fn(source_bytes)
        except Exception as exc:
            return ConversionResult(
                rejected=True,
                reject_reason=f"OCR failed: {type(exc).__name__}: {exc}",
            )

        if not ocr_text or not ocr_text.strip():
            return ConversionResult(
                rejected=True,
                reject_reason="OCR produced no text.",
            )

        # MM-5: Scan OCR output for injections
        injection = _check_injection(ocr_text)
        if injection:
            return ConversionResult(
                rejected=True,
                reject_reason=(
                    f"MM-5: OCR output contains injection pattern: {injection!r}. "
                    "Image contains adversarial text; rejected."
                ),
            )

        # MM-2: Warn if alt_text and source_description both absent
        warnings = []
        if not alt_text and not source_description:
            warnings.append(
                "MM-2: No alt_text or source_description provided for image. "
                "Citation will not be intelligible to users."
            )

        # Low confidence warning
        if confidence < self.min_confidence:
            warnings.append(
                f"MM-1: OCR confidence {confidence:.2f} below threshold "
                f"{self.min_confidence:.2f}. Text may contain errors."
            )

        modality_meta = ModalityMetadata(
            modality=ModalityType.IMAGE,
            source_id=source_id,
            source_description=source_description,
            alt_text=alt_text,
            page_number=page_number,
            conversion_warnings=warnings,
        )
        return ConversionResult(
            chunks=[(ocr_text.strip(), modality_meta)],
            warnings=warnings,
        )


# ══════════════════════════════════════════════════════════════════════════════
# AudioConverter
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class AudioSegment:
    """One segment of a transcript with its timestamp."""
    text: str
    start_s: float
    end_s: float


class AudioConverter:
    """
    Converts an audio transcript (already-transcribed text with timestamps)
    to text chunks.

    In this architecture, the speech-to-text step is performed separately
    (by Whisper, Amazon Transcribe, or similar). AudioConverter receives
    the transcript JSON and splits it into chunks by segment.

    The transcript format expected:
        [
            {"text": "Refunds are processed within 30 days.", "start": 0.0, "end": 4.2},
            {"text": "Contact support for exceptions.", "start": 4.2, "end": 7.8},
            ...
        ]

    Args:
        max_segment_chars: Maximum characters per chunk. Segments are merged
                           until this limit is reached.
    """
    modality = ModalityType.AUDIO

    def __init__(self, max_segment_chars: int = 500) -> None:
        self.max_segment_chars = max_segment_chars

    def convert(
        self,
        source_id: str,
        source_bytes: bytes,
        metadata: Optional[dict] = None,
    ) -> ConversionResult:
        import json as _json
        meta = metadata or {}

        try:
            segments_raw = _json.loads(source_bytes.decode("utf-8"))
        except Exception as exc:
            return ConversionResult(
                rejected=True,
                reject_reason=f"Transcript parse error: {exc}",
            )

        if not isinstance(segments_raw, list):
            return ConversionResult(
                rejected=True,
                reject_reason="Transcript must be a JSON array of segment objects.",
            )

        # Parse segments
        segments: list[AudioSegment] = []
        for i, seg in enumerate(segments_raw):
            text = str(seg.get("text", "")).strip()
            start = float(seg.get("start", 0.0))
            end = float(seg.get("end", start))
            if not text:
                continue
            segments.append(AudioSegment(text=text, start_s=start, end_s=end))

        if not segments:
            return ConversionResult(
                rejected=True,
                reject_reason="Transcript contains no non-empty segments.",
            )

        # Merge segments into chunks up to max_segment_chars
        chunks: list[tuple[str, ModalityMetadata]] = []
        current_text = ""
        current_start = segments[0].start_s
        current_end = segments[0].end_s

        for seg in segments:
            if current_text and len(current_text) + len(seg.text) + 1 > self.max_segment_chars:
                # MM-5: injection scan on accumulated text
                injection = _check_injection(current_text)
                if injection:
                    return ConversionResult(
                        rejected=True,
                        reject_reason=f"MM-5: Transcript contains injection: {injection!r}",
                    )
                modality_meta = ModalityMetadata(
                    modality=ModalityType.AUDIO,
                    source_id=source_id,
                    source_description=meta.get("source_description", ""),
                    timestamp_s=current_start,
                )
                chunks.append((current_text.strip(), modality_meta))
                current_text = seg.text
                current_start = seg.start_s
                current_end = seg.end_s
            else:
                current_text = (current_text + " " + seg.text).strip() if current_text else seg.text
                current_end = seg.end_s

        if current_text:
            injection = _check_injection(current_text)
            if injection:
                return ConversionResult(
                    rejected=True,
                    reject_reason=f"MM-5: Transcript contains injection: {injection!r}",
                )
            modality_meta = ModalityMetadata(
                modality=ModalityType.AUDIO,
                source_id=source_id,
                source_description=meta.get("source_description", ""),
                timestamp_s=current_start,
            )
            chunks.append((current_text.strip(), modality_meta))

        return ConversionResult(chunks=chunks)


# ══════════════════════════════════════════════════════════════════════════════
# TableConverter
# ══════════════════════════════════════════════════════════════════════════════


def _schema_hash(columns: list[str]) -> str:
    """Compute a stable hash of a column list for schema drift detection."""
    normalized = ",".join(col.strip().lower() for col in columns)
    return hashlib.sha256(normalized.encode()).hexdigest()[:16]


class TableConverter:
    """
    Converts CSV/tabular data to text chunks suitable for RAG retrieval.

    Each row (or group of rows) becomes one chunk, formatted as key-value
    pairs: "Column1: value1 | Column2: value2 | ...". This format preserves
    the column semantics in the embedded text.

    Schema drift detection (MM-4):
        If schema_hash is provided in metadata (the hash of a previously-
        ingested version of this table), the converter compares the current
        columns to the expected hash. A mismatch produces a warning and
        includes the schema_hash in ModalityMetadata so the ingestion pipeline
        can flag these chunks for review before they reach the vector store.

    Args:
        rows_per_chunk: Number of CSV rows to combine into one chunk.
        max_cell_chars: Maximum characters per cell value (truncation guard).
    """
    modality = ModalityType.TABLE

    def __init__(
        self,
        rows_per_chunk: int = 5,
        max_cell_chars: int = 200,
    ) -> None:
        self.rows_per_chunk = rows_per_chunk
        self.max_cell_chars = max_cell_chars

    def convert(
        self,
        source_id: str,
        source_bytes: bytes,
        metadata: Optional[dict] = None,
    ) -> ConversionResult:
        meta = metadata or {}
        expected_schema_hash = meta.get("expected_schema_hash", "")

        try:
            text = source_bytes.decode("utf-8", errors="replace")
            reader = csv.DictReader(io.StringIO(text))
            rows = list(reader)
            columns = list(reader.fieldnames or [])
        except Exception as exc:
            return ConversionResult(
                rejected=True,
                reject_reason=f"CSV parse error: {exc}",
            )

        if not columns:
            return ConversionResult(
                rejected=True,
                reject_reason="CSV has no header row.",
            )

        if not rows:
            return ConversionResult(
                rejected=True,
                reject_reason="CSV has a header but no data rows.",
            )

        # Schema drift detection (MM-4)
        current_hash = _schema_hash(columns)
        warnings = []
        if expected_schema_hash and current_hash != expected_schema_hash:
            warnings.append(
                f"MM-4: Schema drift detected for table '{source_id}'. "
                f"Expected hash {expected_schema_hash!r}, got {current_hash!r}. "
                f"Columns: {columns}. Old and new chunks may produce contradictory evidence."
            )

        # Build chunks
        chunks: list[tuple[str, ModalityMetadata]] = []
        for batch_start in range(0, len(rows), self.rows_per_chunk):
            batch = rows[batch_start:batch_start + self.rows_per_chunk]
            row_end = batch_start + len(batch)

            # Format each row as "Col1: val1 | Col2: val2 | ..."
            row_texts = []
            for row in batch:
                parts = []
                for col in columns:
                    val = str(row.get(col, "")).strip()[:self.max_cell_chars]
                    parts.append(f"{col}: {val}")
                row_texts.append(" | ".join(parts))
            chunk_text = "\n".join(row_texts)

            # MM-5: injection scan on table content
            injection = _check_injection(chunk_text)
            if injection:
                return ConversionResult(
                    rejected=True,
                    reject_reason=(
                        f"MM-5: Table '{source_id}' contains injection pattern: "
                        f"{injection!r} in rows {batch_start}–{row_end}."
                    ),
                )

            modality_meta = ModalityMetadata(
                modality=ModalityType.TABLE,
                source_id=source_id,
                source_description=meta.get("source_description", f"Table: {source_id}"),
                row_range=(batch_start + 1, row_end),
                schema_hash=current_hash,
                conversion_warnings=warnings if batch_start == 0 else [],
            )
            chunks.append((chunk_text, modality_meta))

        return ConversionResult(chunks=chunks, warnings=warnings)


# ══════════════════════════════════════════════════════════════════════════════
# MultiModalIngestionPipeline
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class IngestionJob:
    """A unit of work for the multi-modal ingestion pipeline."""
    source_id: str
    source_bytes: bytes
    modality: ModalityType
    tenant_id: str
    allowed_roles: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


@dataclass
class IngestionResult:
    """
    The result of ingesting one IngestionJob.

    Fields:
        chunks:       The ModalityChunks produced (may be empty if rejected).
        warnings:     Non-fatal warnings from the converter or pipeline.
        rejected:     True if the job was rejected.
        reject_reason: Why it was rejected.
    """
    chunks: list[ModalityChunk] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    rejected: bool = False
    reject_reason: str = ""

    @property
    def mm2_violations(self) -> list[ModalityChunk]:
        """Chunks that lack sufficient citation metadata (MM-2)."""
        return [c for c in self.chunks if not c.is_mm2_compliant]


class MultiModalIngestionPipeline:
    """
    The ingestion entry point for multi-modal RAG systems.

    Extends the text-only IngestionPipeline from Chapter 5 with converter
    registration and modality-specific validation.

    Usage:
        pipeline = MultiModalIngestionPipeline(
            converters={
                ModalityType.IMAGE: ImageConverter(ocr_fn=my_ocr),
                ModalityType.AUDIO: AudioConverter(),
                ModalityType.TABLE: TableConverter(),
            }
        )
        result = pipeline.ingest(job)
        if result.rejected:
            logger.error(result.reject_reason)
        for chunk in result.chunks:
            vector_store.add(chunk)

    The pipeline adds a unique chunk_id to each produced chunk using a
    deterministic hash of (source_id, tenant_id, chunk_index).
    """

    def __init__(
        self,
        converters: Optional[dict[ModalityType, ConverterProtocol]] = None,
    ) -> None:
        self.converters: dict[ModalityType, ConverterProtocol] = converters or {}

    def ingest(self, job: IngestionJob) -> IngestionResult:
        """
        Convert and validate one source artifact.

        Returns an IngestionResult. Never raises — errors produce rejected
        results with a reject_reason.
        """
        # TEXT modality: pass through without conversion
        if job.modality == ModalityType.TEXT:
            if not job.source_bytes.strip():
                return IngestionResult(
                    rejected=True,
                    reject_reason="TEXT chunk has no content.",
                )
            content = job.source_bytes.decode("utf-8", errors="replace")
            injection = _check_injection(content)
            if injection:
                return IngestionResult(
                    rejected=True,
                    reject_reason=f"KN-3: Text contains injection pattern: {injection!r}",
                )
            chunk = ModalityChunk(
                chunk_id=self._make_chunk_id(job.source_id, job.tenant_id, 0),
                content=content.strip(),
                tenant_id=job.tenant_id,
                allowed_roles=job.allowed_roles,
                metadata=dict(job.metadata),
            )
            return IngestionResult(chunks=[chunk])

        # Non-text: find and run the converter
        converter = self.converters.get(job.modality)
        if converter is None:
            return IngestionResult(
                rejected=True,
                reject_reason=(
                    f"No converter registered for modality '{job.modality.value}'. "
                    f"Registered: {[m.value for m in self.converters]}"
                ),
            )

        try:
            result = converter.convert(
                source_id=job.source_id,
                source_bytes=job.source_bytes,
                metadata=job.metadata,
            )
        except Exception as exc:
            return IngestionResult(
                rejected=True,
                reject_reason=f"Converter raised: {type(exc).__name__}: {exc}",
            )

        if result.rejected:
            return IngestionResult(
                rejected=True,
                reject_reason=result.reject_reason,
                warnings=result.warnings,
            )

        if not result.chunks:
            return IngestionResult(
                rejected=True,
                reject_reason="Converter produced no chunks.",
                warnings=result.warnings,
            )

        # Build ModalityChunks
        modal_chunks = []
        for idx, (text, modality_meta) in enumerate(result.chunks):
            modal_chunks.append(
                ModalityChunk(
                    chunk_id=self._make_chunk_id(job.source_id, job.tenant_id, idx),
                    content=text,
                    tenant_id=job.tenant_id,
                    allowed_roles=job.allowed_roles,
                    modality=modality_meta,
                    metadata=dict(job.metadata),
                )
            )

        return IngestionResult(
            chunks=modal_chunks,
            warnings=result.warnings,
        )

    def _make_chunk_id(self, source_id: str, tenant_id: str, idx: int) -> str:
        raw = f"{tenant_id}:{source_id}:{idx}"
        return "mm-" + hashlib.sha256(raw.encode()).hexdigest()[:12]
