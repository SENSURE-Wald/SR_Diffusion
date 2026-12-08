"""Adapters for existing paired datasets and DataLoaders."""

from .paired import LoaderDataModule, OpenSRPairAdapter

__all__ = ["LoaderDataModule", "OpenSRPairAdapter"]
