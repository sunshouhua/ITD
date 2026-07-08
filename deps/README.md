此目录用于存放国内网络下无法从 pip 直接安装的 LLaVA 源码。

注意：
- **LLaVA 官方仓库没有 `v1.5` 分支或标签**，`v1.5` 仅指 HuggingFace 上的模型版本（`liuhaotian/llava-v1.5-7b`）。训练代码请使用 LLaVA 的 `main` 分支。
- **基座模型权重**已预置在 `weights/base/`，不需要放到 `deps/` 目录下；本目录仅用于安装 LLaVA Python 包时的源码回退。

如果 `install.sh` 提示无法安装 LLaVA，请按以下方式准备：

1. 从 Gitee 镜像下载（推荐，国内可访问）：
   ```bash
   git clone https://gitee.com/mirrors/LLaVA.git deps/llava
   ```

2. 或从其他可访问 GitHub 的机器下载后上传：
   ```bash
   git clone https://github.com/haotian-liu/LLaVA.git
   # 将 LLaVA 文件夹重命名为 llava 并放到本项目的 deps/ 目录下
   ```

3. 重新运行 `bash install.sh`。

注意：本 deps/llava 目录本身为空占位，不会被提交到版本控制（已在 .gitignore 中忽略）。

