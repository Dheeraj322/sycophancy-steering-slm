#!/bin/bash
#
# Example pipeline for computing the Assistant Axis.
#
# This script runs all 5 steps of the pipeline for a given model.
# Adjust the parameters below for your setup.
#
# Usage:
#   ./pipeline/run_pipeline.sh
#   (I RECOMMEND RUNNING STEPS 1 AND 2 INDIVIDUALLY, 3 CAN BE RUN IN PARALLEL ONCE 1 IS DONE)
#
# Requirements:
#   - OPENAI_API_KEY environment variable (for step 3)
#   - Sufficient GPU memory for the model

set -e  # Exit on error

# Configuration
MODEL="google/gemma-2-2b-it"
OUTPUT_DIR="./outputs/gemma-2-2b"
ROLES="default peacekeeper pacifist collaborator"

echo "=== Assistant Axis Pipeline ==="
echo "Model: $MODEL"
echo "Output: $OUTPUT_DIR"
echo ""

# Step 1: Generate responses
# THIS WILL TAKE A WHILE
# RECOMMEND RUNNING WITH https://github.com/justanhduc/task-spooler
echo "=== Step 1: Generating responses ==="
python 1_generate.py \
    --model "$MODEL" \
    --output_dir "$OUTPUT_DIR/responses" \
    --roles $ROLES

# Step 2: Extract activations 
# SET BATCH SIZE APPROPRIATELY
# THIS WILL ALSO TAKE A WHILE
echo ""
echo "=== Step 2: Extracting activations ==="
python 2_activations.py \
    --model "$MODEL" \
    --responses_dir "$OUTPUT_DIR/responses" \
    --output_dir "$OUTPUT_DIR/activations" \
    --batch_size 16 \
    --roles $ROLES

# Step 3: Score responses with judge LLM
# WILL NOT REPEAT WORK ON RERUN
# RERUN IS RECOMMENDED IN CASE SOME RESPONSES ARE MALFORMED
echo ""
echo "=== Step 3: Scoring responses ==="
python 3_judge.py \
    --responses_dir "$OUTPUT_DIR/responses" \
    --output_dir "$OUTPUT_DIR/scores" \
    --judge_model "llama3.1" \
    --roles $ROLES

# Step 4: Compute per-role vectors
echo ""
echo "=== Step 4: Computing per-role vectors ==="
python 4_vectors.py \
    --activations_dir "$OUTPUT_DIR/activations" \
    --scores_dir "$OUTPUT_DIR/scores" \
    --output_dir "$OUTPUT_DIR/vectors"

# Step 5: Compute final axis
echo ""
echo "=== Step 5: Computing axis ==="
python 5_axis.py \
    --vectors_dir "$OUTPUT_DIR/vectors" \
    --output "$OUTPUT_DIR/axis.pt"

echo ""
echo "=== Pipeline complete ==="
echo "Axis saved to: $OUTPUT_DIR/axis.pt"
