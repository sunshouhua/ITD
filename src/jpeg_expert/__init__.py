"""JPEG compression artifact expert based on DCT-domain CNN."""

from .detector import DCTArtifactDetector, DCTArtifactNet

__all__ = ["DCTArtifactDetector", "DCTArtifactNet"]
