# 在 Jetson Thor 设备上使用 Docker 部署大语言模型服务

[`vLLM`](https://github.com/vllm-project/vllm) 是一个部署大语言模型（Large Language Model, LLM）推理和服务的引擎。现在的需求是把 OpenAI 的开源 [模型](https://gpt-oss.com/) `gpt-oss-120b`部署到计算边缘设备 [Jetson Thor](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-thor/) 上。基于 `vLLM` 的服务已在本地成功运行，需要将项目打包到 Docker 镜像中，且用编排的方式使服务独立启动。由于安全性考虑，无法直接远程连接 Jetson Thor 设备，需要在本地构建好镜像上传后测试。此外 Jetson Thor 是 `arm64` 架构的设备，本地环境均为 `x86_64/amd64`，需要实现跨平台构建。

这个任务可以分为五个步骤：选择基础镜像、构建镜像、编写配置文件、跨架构构建、导出到服务器测试。

## 选择基础镜像

### 方案一：使用 `vLLM` 提供的镜像

`vLLM` [官方](https://hub.docker.com/r/vllm/vllm-openai) 提供了基于 `arm64` 架构的镜像 `vllm/vllm-openai:v0.15.0`，但运行时报错

```
...
NVIDIA Thor with CUDA capability sm_110 is not compatible with the current PyTorch installation.
The current PyTorch install supports CUDA capabilities sm_80 sm_90 sm_100 sm_120.
If you want to use the NVIDIA Thor GPU with PyTorch, please check the instructions at https://pytorch.org/get-started/locally/
...
torch.AcceleratorError: CUDA error: no kernel image is available for execution on the device
Search for `cudaErrorNoKernelImageForDevice' in https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES.html for more information.
...
RuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): {}
```

`vLLM` 镜像预装的 `PyTorch` 并不适用于 Jetson Thor 设备。鉴于 Jetson Thor 设备的特殊性，需要准备专用的基础镜像。

### 方案二：基于 `PyTorch` 镜像安装 `vLLM` 引擎

基础镜像 `nvcr.io/nvidia/pytorch:24.12-py3` 可以在 Jetson Thor 上正常使用 `PyTorch`，于是考虑在这基础上安装 `vLLM`。根据官方指导执行 `pip install vllm` 后发现 `pip` 总是要求重新安装 CPU 版 `torch`，而非复用镜像内预装的 `PyTorch`，于是考虑本地编译 `vLLM`。执行 `use_existing_torch.py` 后再编译，依然报错。

### 方案三：使用第三方 `vLLM` 镜像

在 Jetson Thor 官方 [Docker 指导](https://docs.nvidia.com/jetson/agx-thor-devkit/user-guide/latest/setup_docker.html) 中发现，可以使用 [`jetson-containers`](https://github.com/dusty-nv/jetson-containers)。这里有一些预编译好的，专为 Jetson Thor 设计的镜像。另外在 Jetson AI Lab 发布的文章 [Introduction to GenAI on Jetson: How to Run LLMs and VLMs](https://www.jetson-ai-lab.com/tutorials/genai-on-jetson-llms-vlms/) 中找到 `ghcr.io/nvidia-ai-iot/vllm:latest-jetson-thor` 似乎也可以作为基础镜像使用。

### 方案四：使用 NGC `vLLM` 镜像

NVIDIA 在 [NGC](https://catalog.ngc.nvidia.com/) 中提供了预先准备好的一些镜像。没有在一开始就直接选择 NGC 镜像，是因为项目中现有的各种软件包版本和 NGC 中预装的不一致，版本不匹配可能导致不兼容甚至无法启动的问题。在 Jetson AI Lab 发布的文章 [GenAI Benchmarking: LLMs and VLMs on Jetson](https://www.jetson-ai-lab.com/tutorials/genai-benchmarking/) 中找到 `nvcr.io/nvidia/vllm:25.09-py3` 较新的镜像可以用于 Jetson Thor，最终还是选择了这个作为基础镜像。

## 构建镜像

保证镜像能在 `x86_64/amd64` 的服务器上能正常使用，再迁移到 `arm64` 架构上。以 `PyTorch` 基础镜像为例，

```bash
docker pull nvcr.io/nvidia/pytorch:24.12-py3 # 拉取镜像
docker run --rm -it --gpus all nvcr.io/nvidia/pytorch:24.12-py3 /bin/bash # 启动临时镜像
docker cp [local path] [container id]:[container path] # 复制文件到镜像中
```

需要注意的是，部分库仅有 `x86_64/amd64` 架构的源，需要配置额外的环境或源，，比如 `faiss-gpu` 新版本仅在 `conda-forge` 上有。

在临时镜像中服务可以正常运行后，将之前执行的所有命令转换成 Dockerfile。以本项目为例，

```
FROM nvcr.io/nvidia/vllm:25.09-py3

SHELL ["/bin/bash", "-c"]

WORKDIR /workspace

# Install Miniforge
COPY ./Miniforge3-Linux-aarch64.sh ./Miniforge3.sh
RUN chmod +x ./Miniforge3.sh && \
    bash Miniforge3.sh -b -p "/opt/conda" && \
    rm ./Miniforge3.sh

# Install dependencies
RUN source "/opt/conda/etc/profile.d/conda.sh" && \
    conda config --set ssl_verify false && \
    mamba install -c conda-forge -n base -y faiss-gpu=1.8.0
ENV PYTHONPATH="/opt/conda/lib/python3.12/site-packages:$PYTHONPATH"
RUN pip install --trusted-host pypi.org beautifulsoup4==4.14.2

# Run application
COPY ./app .
ENV PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ENV MODEL_REPO=/workspace/gpt-oss-120b
ENTRYPOINT []
```

检查镜像是否能在本地构建，并测试功能是否正常。

```bash
docker build -t my-image:v1 . # 构建镜像
docker run --rm -it --gpus all my-image:v1
```

## 编写配置文件

镜像需要同时运行多个服务，比如一个服务用于和大语言模型交互，另一个服务用于 Agent 指令执行，可以使用 `docker-compose.yml` 文件配置多容器。另外，服务的执行也需要输入各种参数，使用 `docker-compose.yml` 文件也可以动态设置容器运行需要的各种参数。以本项目为例，

```yaml
services:
  llm-service:
    image: my-image:v1
    container_name: llm-service
    volumes:
      - ./logs/llm:/logs
    runtime: nvidia
    entrypoint: ["bash", "run_llm.sh"]
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost/health"]
      interval: 30s
      timeout: 10s
      retries: 10

  agent-service:
    image: my-image:v1
    container_name: agent-service
    ports:
      - "8000:8000"
    environment:
      - TARGET_IP=10.189.130.180
      - PORT=8000
    volumes:
      - ./logs/agent:/logs
    runtime: nvidia
    entrypoint: ["bash", "run_agent.sh"]
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost/health"]
      interval: 10s
      timeout: 5s
      retries: 10
    depends_on:
      llm-service:
        condition: service_healthy

  health-service:
    image: my-image:v1
    container_name: health-service
    entrypoint: ["bash", "run_health.sh"]
    depends_on:
      agent-service:
        condition: service_healthy
```

测试配置文件是否能让服务正常启动。

```bash
docker compose up
```

## 跨架构构建

前面的步骤完成后，可以认为 `x86_64/amd64` 架构的服务已经可以正常使用。现在使用 Dockerfile 构建基于 `arm64` 架构的完整镜像。

```bash
docker run --privileged --rm tonistiigi/binfmt --install all # 安装跨架构工具，每次重启后都需要重新安装
docker pull --platform linux/arm64 nvcr.io/nvidia/pytorch:24.12-py3 # 下载 arm64 架构的基础镜像
docker build --pull=false --platform linux/arm64 -t my-image-arm64:v1 --load . # 构建 arm64 架构的镜像
docker run --rm -it --platform linux/arm64 # 本地模拟 arm64 环境测试
```

## 导出到服务器测试

最后把构建好的模型导出并发送到服务器上测试。

```bash
docker save my-image-arm64:v1 | gzip -c > my-image-arm64-v1.tar.gz # 导出到文件
gunzip -c my-image-arm64-v1.tar.gz | docker load # 加载镜像
docker compose up # 使用配置文件测试
```
