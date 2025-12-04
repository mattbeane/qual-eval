# qual-eval

**Qualitative content evaluation toolkit** - Discover, measure, and calibrate quality dimensions in text content.

## The Core Insight

Most evaluation systems start with a rubric and score content against it. This toolkit inverts that:

```
content → discover quality dimensions → calibrate measurement → evaluate → feedback
```

You can enter at any point. You don't need a predefined rubric. The system can discover what dimensions of quality exist in your content and help you build measurement tools around them.

## Pipeline Stages

### 1. Discovery
*What dimensions of quality exist in this content?*

- **Blind Summary** - Assess quality without any rubric, identifying strengths/weaknesses organically
- **Theme Extraction** - Find recurring quality themes across a corpus of content

### 2. Measurement
*How do we measure those dimensions?*

- **Rubric Definition** - Formal criteria with rating levels and point ranges
- **Pairwise Comparison** - Direct A vs B quality judgments ("which is better?")
- **Bradley-Terry Ranking** - Derive ordinal rankings from pairwise comparisons

### 3. Calibration
*Is our measurement accurate?*

- **Prediction Delta** - Compare blind assessment to rubric scores (detects leniency)
- **Ceiling Detection** - Find score compression at top of scale
- **Coverage Gaps** - What quality dimensions is the rubric missing?

### 4. Evaluation
*Apply measurement to content*

- **Score** - Apply rubric criteria to content
- **Rank** - Produce ordinal rankings via pairwise comparisons

### 5. Feedback
*Generate useful output*

- **Quantitative** - Scores, distributions, statistics
- **Qualitative** - Strengths, growth areas, recommendations

## Key Capabilities

### Rubric-Free Evaluation
Evaluate content quality without defining criteria upfront. The blind summary approach identifies what matters in the content itself.

### Criterion Discovery
Analyze "themes not captured by rubric" across a corpus to discover what your rubric should include but doesn't.

### Ceiling Effect Detection
Find when your rubric can't distinguish quality differences. Bradley-Terry comparisons revealed **580x quality differences** among submissions that all scored 9/10 on a rubric.

### Differentiated Feedback at Ceiling
Even when scores are maxed out, generate specific feedback about *why* top performers are top, and where they can still grow.

### Multi-Run Aggregation
Run evaluation multiple times and aggregate results with confidence weighting. Flag high-variance items for human review.

## Installation

```bash
pip install qual-eval
```

## Quick Start

```python
from qual_eval.discovery import BlindSummary
from qual_eval.measurement import pairwise_compare, bradley_terry_rank
from qual_eval.calibration import detect_ceiling_effects

# Discover quality dimensions without a rubric
summary = BlindSummary(content="...")
print(summary.strengths)
print(summary.weaknesses)
print(summary.overall_quality)

# Compare two pieces of content directly
winner = pairwise_compare(content_a, content_b, criterion="clarity")

# Rank a corpus using Bradley-Terry
rankings = bradley_terry_rank(contents, criterion="overall_quality")

# Check if your rubric has ceiling effects
ceiling_report = detect_ceiling_effects(scores, rubric)
```

## Use Cases

- **Education**: Grade assignments, discover what rubrics miss, generate student feedback
- **Content Moderation**: Evaluate content quality at scale without rigid rules
- **Hiring**: Assess written work samples with calibrated criteria
- **Research**: Analyze qualitative data with reproducible measurement
- **Product**: Evaluate user-generated content, reviews, documentation

## Architecture

```
qual_eval/
├── discovery/           # What dimensions of quality exist?
│   ├── blind_summary.py
│   └── theme_extraction.py
├── measurement/         # How do we measure them?
│   ├── rubric.py
│   ├── pairwise.py
│   └── bradley_terry.py
├── calibration/         # Is measurement accurate?
│   ├── prediction_delta.py
│   ├── ceiling_detection.py
│   └── coverage_gaps.py
├── evaluation/          # Run the eval
│   ├── score.py
│   └── rank.py
└── feedback/            # Generate output
    ├── quantitative.py
    └── qualitative.py
```

## Origin

Built from insights gained while developing a Monte Carlo-style automated grading system. We discovered that the tools for validating grading accuracy were more generally useful than the grading system itself.

The key realization: **the rubric is a lens for seeing quality, not the goal**. This toolkit helps you develop, calibrate, and apply that lens.

## License

MIT
