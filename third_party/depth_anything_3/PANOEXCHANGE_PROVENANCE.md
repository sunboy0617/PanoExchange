# Source provenance

This directory copies the existing Depth Anything 3 component used by the
PanoExchange experiments, as vendored in GenRec. Source headers identify
ByteDance and other original copyright holders and Apache-2.0 licensing.
The source snapshot includes GenRec's optional-export import fallback in api.py.
PanoExchange's metric alignment adaptation remains in its own DepthBackend;
no original source directory was modified.

Copied for standalone runtime on 2026-12-10, excluding Python bytecode caches.
Do not install the full GenRec project to satisfy this dependency: the inference
entry point adds this directory's parent to Python's search path.
