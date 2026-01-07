# Handwriting to LaTeX (MVP)

This project explores converting stylus-based handwritten mathematics into LaTeX in near real time.

## Scope
- Stylus stroke input (x, y, time, pen state)
- Focus on linear algebra and ML foundational math
- MVP-first, research-oriented

## Status
Scaffold only.


## MVP Data Contract

Input:
- Sequence of stroke points: (x, y, Δt, pen_state)

Output:
- Tokenized LaTeX sequence

This contract is fixed for the MVP.
