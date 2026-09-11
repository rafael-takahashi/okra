## Context
- Screen-region OCR for Japanese game text on Wayland: select a region, recognize it, copy it.
- Python 3, manga-ocr (PyTorch) for recognition, OpenCV + Pillow for layout analysis.
- grim/slurp capture, wl-clipboard + libnotify output; warm daemon over a Unix socket.

## Rules
- Follow Single Responsibility Principle and keep functions in the range of 4-20 lines and files less than 500 lines.
- Avoid deep nesting. Use early returns.
- Functions, interfaces and variable names MUST be greppable (avoid generic names like `data` or `handler`).
- TDD is required. Every function should have corresponding tests, especially edge cases. Test mocks should be centralized in mock intefaces/structs, not inline stubs.
- Keep/Add only comments that provide implementation decisions and reasoning as useful context.
- Follow conventional commits
