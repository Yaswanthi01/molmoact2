# Batch conversion of Panda checkpoints to Hugging Face format

This converts the selected drawer, cup-stacking, and sorting milestones into
local Hugging Face-format checkpoints. Nothing is uploaded to the Hugging Face
Hub.

## Output layout

All converted checkpoints are written below the checkpoint workspace:

```text
hf_checkpoints/
├── drawer/
│   ├── full/stepXXXXX/
│   └── lora/stepXXXXX/
├── cup/
│   ├── full/stepXXXXX/
│   └── lora/stepXXXXX/
└── sort/
    ├── full/stepXXXXX/
    └── lora/stepXXXXX/
```

LoRA exports use the corresponding `stepXXXXX-merged` checkpoints, so every
output directory is a standalone Hugging Face checkpoint.

## Optional one-time Hugging Face login

The source model resources are public, so conversion normally works without a
Hugging Face login. If the environment requires authentication, run this once
on the cluster login node:

```bash
cd ~/molmoact2
source .venv_molmoact312/bin/activate
hf auth login
hf auth whoami
```

The token and downloaded Hugging Face resources use the normal account cache
under `~/.cache/huggingface`. Converted models are stored only in the checkpoint
workspace. Do not place a token in the conversion script or commit it to Git.

## Check the plan and source checkpoints

```bash
cd ~/molmoact2/experiments
source ../.venv_molmoact312/bin/activate
export MOLMO_WORKSPACE="$(ws_find molmoact2-checkpoints)"

bash scripts/convert_panda_checkpoints_to_hf.bash --list

bash scripts/convert_panda_checkpoints_to_hf.bash --check
```

The check must report that all 40 source checkpoints are available. Also check
the workspace quota before converting because standalone Hugging Face exports
are large:

```bash
df -h "$MOLMO_WORKSPACE"
du -sh "$MOLMO_WORKSPACE/checkpoints"
```

## Convert all checkpoints

```bash
cd ~/molmoact2/experiments
source ../.venv_molmoact312/bin/activate
export MOLMO_WORKSPACE="$(ws_find molmoact2-checkpoints)"

bash scripts/convert_panda_checkpoints_to_hf.bash --all
```

The converter runs sequentially on CPU and safely skips completed outputs when
restarted. It does not require a GPU. The conversion materializes large FP32
models, so use a machine or interactive compute allocation with approximately
120 GB of RAM. Do not run the complete conversion on a shared login node.

## Monitor progress

In another terminal, count completed conversions:

```bash
find "$(ws_find molmoact2-checkpoints)/hf_checkpoints" \
  -name conversion_complete.json | wc -l
```

Logs are stored in:

```text
$(ws_find molmoact2-checkpoints)/logs/hf_conversion/
```

The converter safely skips completed outputs. It is therefore safe to run
`--all` again. To convert or retry one specific index from `--list`, run:

```bash
bash scripts/convert_panda_checkpoints_to_hf.bash --index 17
```

## Copy converted models to another machine

Run one recursive copy from the destination GPU machine to transfer the complete
organized tree with one SSH authentication:

```bash
scp -r \
  ka_ugqju@uc3.scc.kit.edu:/pfs/work9/workspace/scratch/ka_ugqju-molmoact2-checkpoints/hf_checkpoints \
  /path/on/gpu-machine/
```

Confirm the absolute source path first with `ws_find molmoact2-checkpoints` on
the cluster. This single `scp` invocation transfers the whole organized tree and
therefore requires only one SSH authentication for the transfer.
