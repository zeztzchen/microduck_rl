# 飞特 MicroDuck 新策略上机速查

只要新策略满足 **61 维输入 / 14 维输出 / 50 Hz / 内置归一化**，不需要改 `robotd` 代码，按下面流程即可先在本地飞特仿真验证、再上真机测。

---

## 零、从 Gitee 代码出发：如何配成飞特 HD-1910 版

`gitee.com/microduck68/microduck` 里的 `training/microduck_rl/` 默认仍是官方 **XL330** 执行器（`kp_fw=200`），且未打包飞特舵机的 M6 参数文件。从零改造成飞特 **HD-1910** 版本只需做以下 **4 项配置**：

1. **放入开源 HD-1910 M6 参数文件**（二选一，放到 `robot/hd1910/`）：
   - **飞特官方版**：从 [`ftservo/ftservo-bam`](https://gitee.com/ftservo/ftservo-bam) 拉取 `bam/params/feetech_hd1910_7_4V/m6.json`，接入 Rhoban BAM 时修改 3 个字段：
     - `"actuator": "sts3215"`（原文件为 `"hd1910"`，直接加载会报 `KeyError`）
     - `"error_gain_ratio": 0.98193`（即 `0.163 / 0.166`，对齐飞特纯 P 换算）
     - `"max_velocity": 100.0`（放开 `sts3215` 默认限速）
   - **陆吾版（与 `microduck68` 自训策略同源）**：从 [`LuwuDynamics/xgoduck_rl`](https://github.com/LuwuDynamics/xgoduck_rl) 拉取 `1910_m6.json`（原样即可加载）。
2. **修复 BAM `STS3215Actuator` 初始化报错**：
   - 上游 BAM 只在读日志时创建 `q_target_smooth`，直接跑仿真/训练会报 `AttributeError`；需在 `actuator/friction_dr_bam.py`（训练）和 `scripts/infer_policy.py`（CPU 推理）里补齐 `q_target_smooth` 初始化与 `reset()` 重置。
3. **把执行器从 XL330 换成 HD-1910 + 齿隙**：
   - 在 `src/mjlab_microduck/robot/microduck_constants.py` 中，把 `motor_name="xl330", model="m6", kp_fw=200.0` 替换为：
     `json_path="<上面的m6.json>"`、`kp_fw=5.0`、`vin_range=(6.5, 8.0)`、`vin_drop_gain_range=(0.0, 0.12)`、`vin_min=6.0`、`delay_min_lag=3..6`，并启用 `robot_groundcontact_backlash.xml` + `BacklashEncoderBamActuatorCfg`。
4. **CPU 推理脚本支持加载自定义 JSON**：
   - `scripts/infer_policy.py` 改用 `load_model(json_file=...)` 加载 HD-1910 参数，配合 `kp_fw=5`、`scene_backlash.xml`、`--delay 1` 运行。

> 本地 `microduck_rl` 已帮你完成上述全部 4 项改造（参数在 `src/mjlab_microduck/robot/hd1910/`），直接运行下面命令即可启动飞特版仿真：

```bash
cd /Users/didi/Documents/Code/workspace/microduck_rl

PYTHON_LIBDIR=$(uv run --no-sync python -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')

env -u MUJOCO_GL -u DISPLAY \
  DYLD_FALLBACK_LIBRARY_PATH="$PYTHON_LIBDIR:${DYLD_FALLBACK_LIBRARY_PATH:-/usr/local/lib:/usr/lib}" \
  uv run --no-sync mjpython scripts/infer_policy.py \
    --bam-preset hd1910-feetech \
    --scene src/mjlab_microduck/robot/microduck/scene_backlash.xml \
    --delay 1 \
    --walking /Users/didi/Documents/Code/workspace/microduck/board/microduck-policies/ours/walk.onnx \
    --dance policies/sidekick_reference_v2/model_6000/policy.onnx \
    --ignore-dance-metadata \
    --new-cmd-obs
```

- `--bam-preset` 可选 `hd1910-feetech`（飞特官方）、`hd1910-luwu`（陆吾）或 `xl330`。
- 终端按键：`D` 跳舞/停回 idle，`X` 切回飞特 `walk.onnx` 用方向键测试交接，`0` 复位，`Q` 退出。
- GPU 按飞特参数微调任务：`Mjlab-SideKickReference-Flat-Backlash-MicroDuck-HD1910-Feetech`（或 `-Luwu`）。

---

## 一、上机 3 步走

### 第 1 步：传 `.onnx` 到板子
```bash
ssh microduck@<板子IP> 'mkdir -p ~/policies'
scp policy.onnx microduck@<板子IP>:~/policies/my_skill.onnx
```

### 第 2 步：改配置（先备份！）
板子上只有两个配置文件，区别一句话就能记住：
- **`/etc/microduck/robotd.toml`**：管**加载哪个文件、跑多久、手柄绑哪个键**（最常用，优先级高）。
- **`/opt/robot/policies/current/manifest.json`**：只有**节拍/相位类技能**（如侧踢舞步，需要 `cos/sin` 时钟）才要在这里补周期 `period_s` 和 `end_phase`。

按你的需求三选一：

1. **替换走路/起坐等已有槽位** → 只改 `robotd.toml`：
   ```toml
   [policy]
   walk = "/home/microduck/policies/my_walk.onnx"
   ```
2. **新增普通一次性动作（鞠躬、踢球等）** → 只在 `robotd.toml` 末尾加一段：
   ```toml
   [[policy.skill]]
   name = "my_skill"
   path = "/home/microduck/policies/my_skill.onnx"
   duration = 2.0
   unwind_s = 0.5
   chain = false
   command = [0.0, 0.0, 0.0]
   unwind = [0.0, 0.0, 0.0]
   [policy.skill.params]
   action_scale = 1.0
   gain_ratio = 1.0
   ```
3. **新增节拍/相位动作（如 `sidekick_dance`）** → 上面 `robotd.toml` 照加，再在 `manifest.json` 的 `"policies"` 数组补一条：
   ```json
   {
     "file": "sidekick_dance.onnx",
     "name": "sidekick_dance",
     "kind": "episodic",
     "duration_s": 1.2,
     "unwind_s": 1.0,
     "mode": "walk",
     "command": { "encoding": "phase_skill", "period_s": 1.2, "end_phase": 1.0, "idle": [0, 0, 0] }
   }
   ```

### 第 3 步：热重载（不用重启鸭子）
```bash
ssh microduck@<板子IP> 'python3 -c "import json,socket; s=socket.socket(socket.AF_UNIX); s.connect(\"/run/robotd.sock\"); s.sendall(b\"{\\\"jsonrpc\\\":\\\"2.0\\\",\\\"id\\\":1,\\\"method\\\":\\\"robot.reloadPolicies\\\",\\\"params\\\":{}}\n\"); print(s.recv(4096).decode())"'
```
看到 `"accepted": true` 就生效了。

---

## 二、怎么触发测试？（两种方案任选）

### 方案一：纯 SSH 终端测（最省事，不用改网页和手柄）

**方法 A：一行命令**（放进板子 `~/.bash_aliases`，`source ~/.bash_aliases` 生效）
```bash
duck() {
  python3 -c '
import json, socket, sys
s = socket.socket(socket.AF_UNIX)
s.connect("/run/robotd.sock")
p = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
s.sendall((json.dumps({"jsonrpc":"2.0","id":1,"method":sys.argv[1],"params":p})+"\n").encode())
print(s.recv(65536).decode().strip())
' "$@"
}
```
常用指令：
- `duck robot.health` — 看电量/温度
- `duck robot.init` — 回 HOME（先扶好）
- `duck robot.enable '{"on":true}'` — 开策略
- `duck robot.do '{"skill":"sit_toggle"}'` — 坐/站
- `duck robot.do '{"skill":"my_skill"}'` — **触发新策略**
- `duck robot.relax` — **急停卸力**

**方法 B：单键遥控脚本**（存为板子 `~/key.py`，运行 `python3 ~/key.py`）
```python
import json, socket, sys, termios, tty

def rpc(m, p=None):
    s = socket.socket(socket.AF_UNIX); s.connect("/run/robotd.sock")
    s.sendall((json.dumps({"jsonrpc":"2.0","id":1,"method":m,"params":p or {}})+"\n").encode())
    print(f"[{m}] {s.recv(65536).decode().strip()}\r"); s.close()

KEYS = {
    "h": ("robot.init", {}),
    "e": ("robot.enable", {"on": True}),
    "o": ("robot.enable", {"on": False}),
    "s": ("robot.do", {"skill": "sit_toggle"}),
    "d": ("robot.do", {"skill": "my_skill"}),  # 改成你的技能名
    "r": ("robot.reloadPolicies", {}),
    " ": ("robot.relax", {}),                  # 空格 = 一键急停卸力
}
print("[H]HOME [E]开策略 [O]关策略 [S]坐站 [D]新动作 [R]重载 [空格]急停 [Q]退出\r")
fd = sys.stdin.fileno(); old = termios.tcgetattr(fd)
try:
    tty.setraw(fd)
    while (ch := sys.stdin.read(1).lower()) not in ("q", "\x03"):
        if ch in KEYS: rpc(*KEYS[ch])
finally:
    termios.tcsetattr(fd, termios.TCSADRAIN, old)
```

---

### 方案二：绑到中控网页 / 手柄（适合边走路边测）

- **手柄插电脑，用网页 `http://127.0.0.1:8765/#drive`**：
  十字键只有 **◀（`pad-w`）** 空闲（`▶` 是重启舵机，别占）。改本地 `microduck/console/static/` 两个文件后按 `Cmd+Shift+R` 强刷：
  1. `index.html`：改 `#pad-w` 的 `title` 提示；
  2. `app.js`：`DEFAULT_SKILLS` 加 `dpad_left: "my_skill"`、把 `$("pad-w").disabled` 改为 `skillPad`、加 `bindClick("pad-w", () => doSkill("dpad_left"))`，并在 `pollGamepad()` 绑定 `pressed(14)`。
- **手柄直接连鸭子主板（蓝牙/USB）**：
  直接改板子 `/etc/microduck/robotd.toml` 的 `[pad]` 段（支持 `a/b/x/y/lb/rb`）：
  ```toml
  [pad]
  x = "my_skill"
  ```

---

## 三、安全与还原

1. **先看电量**：电压 **≥ 7.4 V** 再落地测。
2. **先悬空、再吊绳、先短周期**：执行技能期间跌倒保护关闭，手随时放空格 / 急停上。
3. **测试完一键还原**：把备份的 `manifest.json`、`robotd.toml` 拷回原位再热重载；本地网页改过就 `git checkout -- console/static/index.html console/static/app.js`。
