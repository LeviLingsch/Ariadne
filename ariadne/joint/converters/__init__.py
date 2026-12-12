"""Converters, one module per reader family (grid_nc, vtkhdf, h5_schema, vtu), each exposing class Converter
(subclass of ariadne.joint.run.ConverterBase), or per-dataset classes named in registry.yaml `converter:`.
_reference.py holds two worked examples (cone2d, riemann2d) used by the unit tests."""
