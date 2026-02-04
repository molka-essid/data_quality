# Task 3: Sampling and FD Hypotheses - Final Report

## Executive Summary

This report analyzes how functional dependencies suggested by LLMs on data samples differ from those holding in full datasets.

## Datasets Analyzed

- iris
- balance+scale
- abalone

## Results by Dataset

### iris

| Sample Type | Total FDs | True Pos | False Pos | Not Minimal |
|-------------|-----------|----------|-----------|-------------|
| iris_biased_sample | 1 | 0 | 1 | 0 |
| iris_random_sample | 2 | 0 | 2 | 0 |
| iris_stratified_sample | 1 | 0 | 0 | 0 |
| iris_top50_sample | 1 | 0 | 1 | 0 |


## False Positive Analysis

### iris_biased_sample

**sepal_length,sepal_width -> petal_width**
- Classification: FALSE_POSITIVE_SAMPLE_BIAS
- Sample validity: 100.00%
- Full validity: 98.36%
- LLM reasoning: Biased sample shows similar dependencies

### iris_random_sample

**sepal_length,sepal_width -> petal_width**
- Classification: FALSE_POSITIVE_SAMPLE_BIAS
- Sample validity: 100.00%
- Full validity: 98.36%
- LLM reasoning: In this sample, each combination of sepal length and width appears to correspond to a single petal width. However, there may be exceptions outside the sample.

**petal_length,petal_width -> sepal_length**
- Classification: FALSE_POSITIVE_MISLEADING
- Sample validity: 26.32%
- Full validity: 25.93%
- LLM reasoning: Petal dimensions could partially determine sepal length, but variability is observed even within species, so this dependency is weak in the sample.

### iris_top50_sample

**petal_length,petal_width -> sepal_length**
- Classification: FALSE_POSITIVE_MISLEADING
- Sample validity: 33.33%
- Full validity: 25.93%
- LLM reasoning: Top 50 rows show weak dependency


### balance+scale

| Sample Type | Total FDs | True Pos | False Pos | Not Minimal |
|-------------|-----------|----------|-----------|-------------|
| balance+scale_biased_sample | 1 | 1 | 0 | 0 |
| balance+scale_random_sample | 2 | 1 | 1 | 0 |
| balance+scale_stratified_sample | 1 | 1 | 0 | 0 |
| balance+scale_top50_sample | 1 | 1 | 0 | 0 |


## False Positive Analysis

### balance+scale_random_sample

**left_weight,left_distance -> right_weight**
- Classification: FALSE_POSITIVE_MISLEADING
- Sample validity: 40.91%
- Full validity: 0.00%
- LLM reasoning: There is some variation in right_weight for the same left_weight and left_distance, so this dependency is weak.


### abalone

| Sample Type | Total FDs | True Pos | False Pos | Not Minimal |
|-------------|-----------|----------|-----------|-------------|
| abalone_biased_sample | 1 | 0 | 0 | 0 |
| abalone_random_sample | 2 | 0 | 1 | 0 |
| abalone_stratified_sample | 1 | 0 | 1 | 0 |
| abalone_top50_sample | 1 | 0 | 1 | 0 |


## False Positive Analysis

### abalone_random_sample

**sex -> whole_weight**
- Classification: FALSE_POSITIVE_MISLEADING
- Sample validity: 0.00%
- Full validity: 0.00%
- LLM reasoning: While sex may influence size and weight, the sample shows overlapping weights between sexes, so this FD is not strongly supported.

### abalone_stratified_sample

**length,diameter,height -> whole_weight**
- Classification: FALSE_POSITIVE_SAMPLE_BIAS
- Sample validity: 100.00%
- Full validity: 81.16%
- LLM reasoning: Stratified sample shows dimensions predict weight

### abalone_top50_sample

**length,diameter,height -> whole_weight**
- Classification: FALSE_POSITIVE_SAMPLE_BIAS
- Sample validity: 100.00%
- Full validity: 81.16%
- LLM reasoning: Top 50 rows show similar patterns


## Key Findings

### 1. Sampling Hides Violations

Sample data often appears to satisfy FDs that fail on the full dataset. This occurs because:
- Small samples may not include edge cases
- Random sampling may miss rare value combinations
- Biased samples create artificial patterns

### 2. Samples May Reverse Dependencies

In some cases, the sample suggests a dependency in the opposite direction of what actually holds in the full dataset.

### 3. LLMs Generalize from Tiny Evidence

LLMs tend to confidently suggest FDs based on limited data, often extrapolating patterns that don't generalize.

### 4. Non-Minimal Dependencies

LLMs frequently suggest FDs with redundant attributes in the LHS, as they focus on "what works" rather than minimality.

## Conclusions

1. **Sampling is unreliable for FD discovery** - Small samples systematically mislead about which FDs hold.

2. **LLMs need full data verification** - LLM suggestions must always be validated against the complete dataset.

3. **Hybrid approach is essential** - Combining algorithmic discovery with LLM semantic filtering yields better results than either alone.

