# myCV_demo
1. 创建虚拟环境
- 方法一：.venv
```sh
# 创建 venv 虚拟环境
python -m venv .venv
# Windows​​:
.\.venv\Scripts\activate
# macOS/Linux​​:
source .venv/bin/activate

# 安装依赖
pip install -r requirements.txt
```

- 方法二：conda
```sh
# 创建 conda 虚拟环境
conda env create -f environment.yml -n aLinChe_myCV_demo
conda activate aLinChe_myCV_demo
```

2. 启动程序
> VSCode 直接点击右上角三角运行 （F5）

3. `Ctrl + 鼠标左键` 跳转链接（http://127.0.0.1:2050）到浏览器