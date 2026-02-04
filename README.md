# Functional Dependencies: The Sampling Problem

**Can Large Language Models (LLMs) discover functional dependencies (FDs) from small data samples?**  
**Spoiler:** ❌ *No — and this project shows why.*

---

##  The Problem

LLMs like **ChatGPT** and **Claude** are excellent at pattern recognition.  
But are they reliable for **functional dependency discovery** when only **small samples** are available?

### Our Experiment
- Give LLMs **50-row samples**
- Ask them to suggest **functional dependencies**
- Validate those FDs on the **full dataset**

###  The Result
**68% false positive rate**

LLMs confidently proposed FDs that **do not hold** in the full data.

---

##  What We Did

###  Workflow

1- Full Dataset (e.g., Iris – 150 rows)
↓

2- 50-row Sample
↓

3- Ask LLM: "What FDs do you see?"
↓

4- LLM Suggests FDs
↓

5- Validate on FULL Dataset
↓

6- Result: Mostly FALSE POSITIVES ❌

---

##  Why This Matters

Functional Dependencies are critical for:

-  Database normalization
-  Data quality validation
-  Schema understanding
-  Query optimization

 **If sample-based FD discovery is unreliable, full-dataset algorithms are mandatory.**

---

##  Quick Start

### Run the Complete Workflow

```bash
# Step 1: Prepare datasets
python workflow.py --setup

# Step 2: Generate samples & LLM prompts
python workflow.py --step 1

# Step 3: (Manual) Send prompts to ChatGPT/Claude and save responses

# Step 4: Validate LLM responses on full datasets
python workflow.py --step 2

# Step 5: Generate analysis reports
python workflow.py --step 3


## What You Get
task3_results/
├── 12 sample CSV files
├── 12 LLM prompts
├── Validation results (JSON)
├── Final report (Markdown)
└── Summary statistics

