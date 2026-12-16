#!/usr/bin/env bash
# ═══════════════════════════════════════════════════════════════
# 一键套餐: 同步参数 → 量化 + 导出 → 混合测试
#
# 用法:
#   bash quantize/run_all.sh                  # 完整三步（会开 MuJoCo 窗口）
#   HEADLESS=1 bash quantize/run_all.sh       # 第 3 步换成无窗口快速验证
#   WALK_CKPT=model_9400.pt bash quantize/run_all.sh   # 换 checkpoint
#   SKIP_SYNC=1 SKIP_QUANT=1 bash quantize/run_all.sh  # 只跑测试
#
# 换 run 改下面 4 个默认值，或从环境变量传。
# 注意：TASK 与 RUN_NAME 必须配套；--checkpoint 要带 .pt。
# ═══════════════════════════════════════════════════════════════
set -euo pipefail

BALANCE_DIR=/home/xxx/ubuntu_software/unilab/UniLab/src/unilab/envs/locomotion/balance_infantryv1
LOGS_DIR=/home/xxx/ubuntu_software/unilab/UniLab/logs/rsl_rl_sequence

WALK_RUN=${WALK_RUN:-$LOGS_DIR/BalanceInfantryV1JoystickFlat/2026-12-05_23-07-35_mujoco}
WALK_CKPT=${WALK_CKPT:-model_9000.pt}
JUMP_RUN=${JUMP_RUN:-$LOGS_DIR/BalanceInfantryV1Jumpvf/2026-12-06_11-56-47_mujoco}
JUMP_CKPT=${JUMP_CKPT:-model_7300.pt}
SCENE=${SCENE:-step}
JUMP_HOLD=${JUMP_HOLD:-1.5}
CMD_VEL=${CMD_VEL:-1.0}
CALIB_SAMPLES=${CALIB_SAMPLES:-10000}
# 校准场景：flat / step / rough / flat_slope / rough_slope / crawl_slope
# 默认 calib_scene 是 rmuc，需要 assets/RMUC2026 下的 obj，本地没有 → 用 flat
CALIB_SCENE=${CALIB_SCENE:-flat}

cd "$BALANCE_DIR"

for _f in "$WALK_RUN/$WALK_CKPT" "$JUMP_RUN/$JUMP_CKPT"; do
  [ -f "$_f" ] || { echo "缺少 checkpoint: $_f" >&2; exit 1; }
done

echo "== walk: $WALK_RUN/$WALK_CKPT"
echo "== jump: $JUMP_RUN/$JUMP_CKPT"

if [ "${SKIP_SYNC:-0}" != "1" ]; then
  echo "== [1/3] 同步参数（兜底用：混合回放每个模型读自己的 run_config.json）"
  uv run python quantize/sync_trained_params.py \
    --run "$WALK_RUN" --checkpoint "$WALK_CKPT"
fi

if [ "${SKIP_QUANT:-0}" != "1" ]; then
  echo "== [2/3] 量化 + 校准 + 导出 ONNX / C 头文件"
  uv run python quantize/quantize_model.py \
    --input "$WALK_RUN/$WALK_CKPT" \
    --static --calib_from_sim --calib_scene "$CALIB_SCENE" --calib_samples "$CALIB_SAMPLES"
fi

echo "== [3/3] 混合测试"
if [ "${HEADLESS:-0}" = "1" ]; then
  uv run python quantize/test_quantized_mix.py \
    --model "$WALK_RUN/$WALK_CKPT" \
    --jump_model "$JUMP_RUN/$JUMP_CKPT" \
    --scene "$SCENE" --auto_jump --cmd_vel "$CMD_VEL" --jump_hold "$JUMP_HOLD" \
    --headless --headless_steps "${HEADLESS_STEPS:-3000}"
else
  uv run python quantize/test_quantized_mix.py \
    --model "$WALK_RUN/$WALK_CKPT" \
    --jump_model "$JUMP_RUN/$JUMP_CKPT" \
    --scene "$SCENE" --auto_jump --cmd_vel "$CMD_VEL" --jump_hold "$JUMP_HOLD"
fi
