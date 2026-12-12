# Persona-Based Activation Steering for Sycophancy in Small Language Models

**Course:** CS 6120 — Natural Language Processing  
**Institution:** Northeastern University, Khoury College of Computer Sciences

## Overview

Large language models often exhibit **sycophancy**—agreeing with a user's stated opinion even when it compromises objectivity or factual accuracy. Activation steering offers a lightweight way to study and control this behavior without retraining the model, by adding a steering vector directly to the model's internal middle-layer activations at inference time.

This project tests whether lightweight persona-based steering vectors (built from a single role prompt and three neutral questions) can rival targeted Contrastive Activation Addition (CAA) vectors in **Small Language Models (2B–3B parameters)**. We evaluate four models across two architectures and alignment stages—**Gemma 2 2B (Base & Instruct)** and **Llama 3.2 3B (Base & Instruct)**—using A/B counterbalanced prompts, random-vector noise baselines, and norm-calibrated steering strengths.

## Key Findings

- **Targeted CAA is the most reliable at small scale:** CAA consistently steered sycophancy in both directions across all four models, while lightweight personas had narrow effective windows and broke down easily.
- **Conformist steering failure isn't just RLHF:** Conformist personas (Pacifist, Collaborator) failed to increase sycophancy even in unaligned Base models (0/8).
- **Collapse scales with layer norm, not raw α:** Both Gemma and Llama break down in a similar norm-relative range (~80–217% of middle-layer activation norm), though persona steering direction does not transfer cleanly across model families.

## Repository Structure

- `Sycophancy_Steering_main/` — Experiment scripts and model directories (`gemma`, `gemma_base`, `llama_3b`, `llama_3b_base`), adapted from the base paper's codebase.
- `Dataset/` — Evaluation and CAA training datasets.
- `Vectors/` — Persona and steering vector resources.
- `extract_personas_2b.py` & `view_gibberish.py` — Helper scripts for persona extraction and semantic collapse inspection.
- `requirements.txt` — Python dependencies.
