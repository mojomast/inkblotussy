# Inkblot — Rorschach Test for Code

**Personality profiling via implementation style.** Inkblot analyzes Python source code to reveal the cognitive fingerprint of its author — not what the code does, but *how the developer thinks*.

## The 8 Rorschach Dimensions

| Dimension | What It Measures | Low End | High End |
|-----------|-----------------|---------|----------|
| **Abstraction Tendency** | Class hierarchies, generics, interfaces | Flat scripts | Deep hierarchies with ABCs |
| **Error Orientation** | try/except, assertions, defensive checks | YOLO coding | Paranoid defense |
| **Naming Philosophy** | Variable/function name lengths | `f`, `x`, `n` | `get_user_by_email_address` |
| **Control Flow Style** | Early returns vs nested blocks | Guard clauses | Deep nesting, single exit |
| **Data Structure Choice** | Enums, dataclasses, namedtuples | Raw dicts/lists | Rich type systems |
| **State Management** | Mutable vs immutable patterns | Pure functions | Global state, mutations |
| **Decomposition Pattern** | Function/method granularity | Monoliths | Micro-functions |
| **Comment Density** | Documentation-to-code ratio | Self-documenting | Liberally commented |

## Installation

```bash
pip install -e .
```

For radar chart visualization:
```bash
pip install -e ".[chart]"
```

## Usage

### Profile a codebase

```bash
inkblot profile --path ./my_project
```

### Profile a specific author

```bash
inkblot profile --path ./my_project --author "Jane Doe"
```

### Fingerprint attribution

```bash
inkblot fingerprint --path ./anonymous_code.py
```

### Compare two codebases

```bash
inkblot compare ./project_a ./project_b
```

### JSON output

```bash
inkblot profile --path ./my_project --json
```

## Architecture

```
inkblot/
├── models.py       # Data models (DimensionScores, DeveloperProfile, etc.)
├── extractor.py    # AST-based feature extraction from Python source
├── scorer.py       # Maps extracted features to 8 Rorschach dimensions
├── profiler.py     # Orchestrates extraction → scoring → profiling
├── narrative.py    # Generates human-readable personality descriptions
├── comparer.py     # Developer-to-developer comparison (cosine similarity)
├── fingerprint.py  # Anonymous code attribution via style matching
├── diversity.py    # Team cognitive diversity analysis
├── codebase.py     # Whole-codebase profiling with contributor weighting
├── review_guide.py # PR review recommendations based on author profile
├── radar.py        # Radar chart rendering (text or matplotlib)
└── cli.py          # Command-line interface
```

## The Science

Inkblot is inspired by research in **programming psychology** — the observation that developers have consistent, measurable coding habits that form a "cognitive fingerprint." Just as the Rorschach test reveals personality through interpretation of ambiguous stimuli, Inkblot reveals developer cognition through analysis of implementation style.

The 8 dimensions capture orthogonal axes of cognitive style:
- **Abstraction vs Concretion** — How much structure a developer imposes
- **Prevention vs Reaction** — Whether code anticipates failure or handles it after
- **Expressiveness vs Brevity** — Naming as communication tool
- **Linearity vs Branching** — How control flow reflects thought structure
- **Typing vs Flexibility** — Data modeling philosophy
- **Immutability vs Mutation** — State management worldview
- **Decomposition vs Consolidation** — Problem decomposition instinct
- **Documentation vs Self-Expression** — How intent is communicated

## License

MIT
