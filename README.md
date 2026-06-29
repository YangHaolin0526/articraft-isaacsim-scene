# Animis — Sim-Ready Articulated Asset Pipeline

从一句物体描述，自动生成面向 **Isaac Sim (PhysX)** 的 **URDF** sim-ready 资产：
刚体 / 铰链关节 (revolute·prismatic·continuous) / 软体 (FEM deformable)。
完整设计与决策见 [`TECH_REPORT.md`](TECH_REPORT.md)。

```
catalog ─▶ stage1 图 ─▶ stage2 mesh ─▶ stage3 视觉分割 ─▶ stage4 URDF/物理 ─▶ 动作 demo
(去重)     qwen-image   Hunyuan3D-2.1   Blender+视觉LLM    box碰撞+Isaac物理   keyframe渲染
```

**stage3 是核心**：自动化 `/data/ruanshouwei/bins_work/.claude/skills/sim-ready-segment`
（Claude+Blender 写世界坐标谓词切割）的人在环闭环——用视觉 LLM 看渲染图自动写/迭代谓词，
既保住该方法的分割质量，又能批量。

## 用法

```bash
cd pipeline
export PYTHONPATH=.

# 1) 生成去重资产目录（registry.json 全局防重复）
python catalog.py generate --n 12 --kind articulated
python catalog.py generate --n 6  --kind rigid
python catalog.py generate --n 6  --kind deformable
python catalog.py list

# 2) 跑单个资产端到端（可续跑：已完成的 stage 自动跳过）
python orchestrate.py two_drawer_filing_cabinet --gpu 0

# 3) 批量（多 GPU、可续跑、跳过已完成、绝不重复）
python batch.py --kind articulated --concurrency 3 --gpus 0,3
python batch.py --slugs ceramic_coffee_mug,plush_teddy_bear

# 单 stage 调试
python stage1_image.py <slug>
python stage2_mesh.py  <slug> --gpu 0 --mode shape   # full = 带贴图(慢)
python segment_agent.py <slug> --max-iters 4
python stage4_physics.py <slug>
```

## 每个资产的产物 `assets/<slug>/`

```
input.png                 参考图 (moving part 轻微开启以露缝)
whole_shape.glb           Hunyuan3D 重建
seg/normalized.glb        归一化网格 (Z上, 底z=0, 居中, 最大维~1)
seg/part_*.glb, obj/*.obj 分割后各部件 (OBJ 供 URDF importer)
seg/segmented.glb         合并(命名部件)
seg/articulation.json     关节: 类型/轴/原点/行程 (几何实测)
seg/seg_*.png             上色分割校验图
seg/plan.json, seg_history.json  视觉LLM谓词与迭代记录
asset.urdf                ★ 链接(box碰撞+mesh视觉+惯量) + 关节(轴/原点/limit/dynamics)
physics.json              ★ Isaac PhysX: 质量/摩擦/恢复系数/关节驱动/求解器/软体材料
demo/demo.mp4 + 帧        关节动作验证
report.md, status.json    单资产报告与状态
```

## 关键依赖
- LLM 网关：`http://115.120.58.214:8082/v1`（见 `config.py`，可用环境变量覆盖）
- 本地 Hunyuan3D-2.1 + `venv-hy3d`（`/data/haolin/...`，权重在 `/data/haolin/.cache/huggingface`）
- Blender 4.5.11（`bin/blender`）、ffmpeg
- 模型：图=`qwen-image-2.0`，视觉分割=`claude-sonnet-4-6`，文本/物理=`gpt-5.5`（均可在 `config.py` 改）
