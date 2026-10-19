# Project instructions for Codex

## Project overview
This is a Python application for grading clinical trachoma photographs. It provides image navigation, zooming, follicle annotations, TF/No TF grading, and CSV exports.

## Development environment
- Development platform: macOS.
- Use the project's existing `.venv` Python environment.
- Do not install or upgrade dependencies without asking.
- Do not alter packaging or distribution settings unless requested.

## Rules for code changes
- Read relevant code before editing.
- Prefer small, targeted changes over rewriting entire files.
- Preserve existing functionality unless explicitly instructed otherwise.
- Preserve keyboard shortcuts, image navigation, zoom and pan behavior, and grading state.
- Maintain compatibility with existing CSV exports and annotation files.
- Do not rename or move patient image files.
- Do not modify original clinical photographs.
- Preserve the existing annotations directory hierarchy and filename conventions.

## Testing and review
- Explain which files and functions were changed.
- Run relevant available tests after modifications.
- If no automated tests exist, explain what should be tested manually.
- Do not delete files or perform destructive Git operations without explicit permission.
- Report any uncertainty about existing behavior instead of guessing.

## Project data
- Treat patient images and grading data as sensitive.
- Do not upload clinical images or patient data to external services.
- Use synthetic or de-identified data for examples and tests when possible.
