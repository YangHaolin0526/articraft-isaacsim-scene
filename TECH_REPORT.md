# Animis Sim-Ready 资产流水线 — 技术报告

> 工作区：`/data/wangyubin/animis/workspace`
> 目标：把"GPT 图 → 生 mesh → 分割 → 写关节 → 标物理"的 agentic 流水线**理顺并自动化**，
> 用质量更好的 **Blender 智能体分割**替换 Hunyuan-Part/PartField，**大批量、去重**地合成
> 面向 **Isaac Sim**（PhysX solver）的 **URDF** sim-ready 资产（刚体 / 铰链关节 / 软体）。
> 本机不跑 Isaac Sim，只产出资产。

---

## 1. 背景与两条已有路线

| 路线 | 位置 | 做法 | 评价 |
|---|---|---|---|
| A. 旧 agentic 流水线 | `/data/haolin/articraft/experiments/articulated_pipeline` | GPT-image → Hunyuan3D mesh → **PartField/Hunyuan-Part 分割** → LLM codegen 写关节/物理 → URDF | 端到端打通；**但神经网络分割质量一般、经常很离谱** |
| B. Claude+Blender 分割 | `/data/ruanshouwei/bins_work` | 人看参考图+渲染 → 写**世界坐标谓词**切割 → 渲染校验 → 迭代 → 导出 part + articulation | **分割质量好**；但人在环、难批量 |

**核心思路**：A 的"自动化端到端"骨架 + B 的"分割质量"。把 B 里"人看渲染图写谓词"的闭环
换成"**视觉 LLM 看渲染图写谓词**"，即可既保质量又能批量。这就是本流水线 stage3 的设计。

---

## 2. 环境审计（2026-06-27 实测）

- **GPU**：8 × NVIDIA L20X（每张 143 GB）。空闲卡 0/3 可用。
- **Blender**：4.5.11 LTS（headless，Cycles-CPU 渲染，~1s/视角@768）。`ffmpeg` 可用。
- **LLM 网关**（`http://115.120.58.214:8082/v1`，OpenAI 兼容，单 key）：490 个模型。
  - 文本：`gpt-5.5`、`claude-opus-4-8`、`gemini-3-pro`、`deepseek-v4-pro`、`qwen3.7-max` …
  - 图像：`qwen-image-2.0`✅、`doubao-seedream-5-0`(≥2048)、`gpt-image-2`(时有 403)、`flux-2-pro` …
  - 视觉：`claude-sonnet-4-6`(~5s)✅、`gpt-5.2`(~5s)✅、`gemini-3-pro`、`qwen3-vl-*`
  - **网关无 3D/mesh 生成** → mesh 必须走本地。
- **本地 mesh 生成**：`Hunyuan3D-2.1`（`hy3dshape`/`hy3dpaint` 代码 + 权重缓存于
  `/data/haolin/.cache/huggingface`），跑在 `Hunyuan3D-2/.venv-hy3d`（torch 2.5.1+cu124，8 卡）。
  实测 shape-only **617k 顶点 / 1.2M 面，14.3s**。
- **本地分割模型**（备用对比）：`Hunyuan3D-Part`、`PartField`、`PartSAM`、`SAMPart3D`、`Point-SAM`。

### 关键踩坑与修复
- 图像：`gpt-image-2` 出现 403、`gemini-3-pro-image` 不支持出图、`seedream` 需 ≥1920² →
  **主图模型改用 `qwen-image-2.0`@1024**，seedream@2048 兜底。
- 视觉：直接发 538KB PNG 时 `gpt-5.5`/`opus` 请求很慢/超时 → **统一 ffmpeg 缩到 512px JPEG**，
  视觉模型改用快而稳的 `claude-sonnet-4-6`（与"Claude+Blender"路线同源），`gpt-5.2` 兜底。
- mesh 脚本 import 时 `os.chdir` 进 Hunyuan 目录会破坏相对路径 → **先记录原始 cwd 再解析参数**。

---

## 3. 统一流水线架构

```
catalog.py        多样化 + 去重 资产目录 (registry.json 全局防重复)
   │
stage1_image.py   资产 spec → 参考图 (qwen-image-2.0)，moving part 轻微开启以露出缝
   │
stage2_mesh.py    参考图 → whole_shape.glb (本地 Hunyuan3D-2.1, venv-hy3d 子进程)
   │
stage3 分割（核心创新，自动化 sim-ready-segment skill）
   ├ seg_driver.py   Blender 侧：normalize → inspect(渲染+几何统计) / segment(谓词切割+导出)
   └ segment_agent.py 视觉 LLM 闭环：看图写世界坐标谓词 → 渲染校验 leakage/missed → 迭代收紧
   │
stage4_physics.py 关节+物理 → URDF + physics.json(Isaac PhysX 边车) + 动作 demo
   │
orchestrate.py / batch.py  端到端 + 可续跑批量
```

**坐标约定**（stage3 内）：mesh 归一化为 Z 向上、底面 z=0、XY 居中、最大维 ≈1.0；
谓词与关节轴都写在此归一化坐标下；渲染 front=−Y 面、side=+X 面、top 俯视。

**面向 Isaac Sim 的产物**（每个资产一个目录）：
- `whole_shape.glb`、`seg/normalized.glb`、`seg/part_*.glb`、`seg/segmented.glb`
- `seg/articulation.json`（关节类型/轴/原点/行程，几何实测）
- `asset.urdf`（link：box 碰撞代理 + mesh 视觉 + 惯量；joint：轴/原点/limits/dynamics）
- `physics.json`（Isaac PhysX：质量/密度/静动摩擦/恢复系数/关节驱动刚度阻尼/求解器提示；软体则含 deformable 材料）
- 渲染校验图、动作 demo

---

## 4. 模型选型（最终）

| 用途 | 模型 | 理由 |
|---|---|---|
| 目录/物理文本推理 | `gpt-5.5` | 文本快、结构化 JSON 稳 |
| 参考图生成 | `qwen-image-2.0` | 1024 稳定可用、质量好 |
| 视觉分割规划/校验 | `claude-sonnet-4-6` | ~5s、空间推理强、与 Claude+Blender 路线同源 |
| mesh 生成 | 本地 `Hunyuan3D-2.1` | 免费、已就绪、shape-only 14s |

---

## 5b. 质量与逻辑审查（按用户要求"好好看看 asset 逻辑是否合理"）

逐一渲染检查后发现并修复的问题：

| 发现 | 判断 | 处理 |
|---|---|---|
| 全是灰模、无贴图 | 视觉保真不足 | 启用 Hunyuan **paint 管线**（`--mode full`），默认产带贴图网格 |
| Blender OBJ 导出**丢贴图** | URDF 视觉变灰 | 改用 **trimesh** GLB→OBJ（写 `map_Kd`+纹理 PNG），每部件独立子目录避免命名冲突 |
| 抽屉关闭时**从柜体后方穿出** | 逻辑不合理 | ①Hunyuan 把开着的抽屉重建成贯穿全柜深的实体（嵌套部件单图重建固有局限）②prismatic 行程改为**几何实测**（前沿突出量，非 LLM 猜测）：上抽屉 0.105m、下抽屉 0.152m；③物理碰撞用干净 box（Isaac 内正确），demo 渲染改**向外滑动**规避穿模视觉假象 |
| 质量按"实心密度×体积"=1820kg | 离谱 | 改为让 LLM 直接给**真实整体质量**（文件柜体 25kg、抽屉 4.5kg、马克杯 0.36kg）|
| 笔记本（薄/扁）重建为**巨大薄板** | Hunyuan 对薄物体差 | 见下"SAM3D 与多视角" |

**SAM3D 实情**：本机 **没有** "SAM 3D Objects"（图→mesh）模型；只有分割类的 SAMPart3D / PartSAM /
Point-SAM（这些是部件分割，非生 mesh），网关也无 3D 生成。因此"Hunyuan 不行就用 sam3d"在本机
**无法直接落地为 mesh 后端**。薄/可动物体的可行改进是 **多视角输入 + Hunyuan3D-2mv 多视图模型**
（真正的多视图一致性需专用多视图扩散，单纯文生图难保证一致）。已记为待办。厚实物体（柜/杯/桶/箱）
Hunyuan 质量很好，构成批量主体。

**已验证的高保真 + 逻辑正确样例**（`assets/`）：
- `two_drawer_filing_cabinet`（articulated）：拉丝钢贴图，body+2 抽屉，2 个 prismatic 关节（轴/原点/几何行程），
  干净外滑 demo，带贴图 OBJ + 自包含 GLB + Isaac physics.json。
- `ceramic_coffee_mug`（rigid）：上釉陶瓷贴图，单 body link，质量 0.36kg。

## 5. 进度日志

- ✅ 环境审计、网关/图像/视觉/mesh 全链路可行性实测通过。
- ✅ 工作区骨架；移植 `blender`/`bcli`/`simready.py`。
- ✅ `catalog.py`：生成首批 12 个去重资产（覆盖 revolute/prismatic/continuous/多关节）。
- ✅ `stage1_image.py`：qwen 出图，抽屉柜参考图质量达标（双抽屉拉出、滑轨可见）。
- ✅ `stage2_mesh.py` + `mesh_hunyuan.py`：Hunyuan3D-2.1 shape-only 14.3s 重建，质量极佳。
- ✅ `seg_driver.py` inspect：归一化 + 4 视角渲染 + 几何统计（bbox/直方图/loose=1）。
- ✅ `segment_agent.py`：视觉 LLM 自动分割闭环。抽屉柜 **1 轮即 clean**，质量达 bins_work 手工水平。
- ✅ `stage4_physics.py`：URDF（box 碰撞+贴图 mesh 视觉+惯量）+ 关节（轴/原点/几何 limit/dynamics）
  + Isaac PhysX `physics.json`（质量/摩擦/恢复/驱动/求解器/软体材料）。
- ✅ 贴图全流程贯通（Hunyuan paint → 分割保纹理 GLB → trimesh 带贴图 OBJ → URDF）。
- ✅ 逻辑修复（见 §5b）：几何实测行程、真实质量、干净 demo。
- ✅ 目录扩充：12 articulated + 6 rigid + 6 deformable（去重）。
- ✅ 端到端 orchestrate + 可续跑多 GPU batch。
- 🔄 带贴图大批量去重生成（进行中）。
- ⏳ 薄/可动物体多视角 mesh（待办）。

（本报告随工作持续更新。）
