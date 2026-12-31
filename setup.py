import pathlib
from setuptools import find_packages, setup
from whisper_live.__version__ import __version__


# The directory containing this file
HERE = pathlib.Path(__file__).parent

# The text of the README file
README = (HERE / "README.md").read_text()

# This call to setup() does all the work
setup(
    name="whisper_live",
    version=__version__,
    description="A nearly-live implementation of OpenAI's Whisper.",
    long_description=README,
    long_description_content_type="text/markdown",
    include_package_data=True,
    url="https://github.com/collabora/WhisperLive",
    author="Collabora Ltd",
    author_email="vineet.suryan@collabora.com",
    license="MIT",
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3 :: Only",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    packages=find_packages(
        exclude=(
            "examples",
            "Audio-Transcription-Chrome",
            "Audio-Transcription-Firefox",
            "requirements",
            "whisper-finetuning"
        )
    ),
    entry_points={
        "console_scripts": [
            "whisper-live-server=whisper_live.cli_server:main",
            "whisper-live-client=whisper_live.cli_client:main",
        ],
    },
    install_requires=[
        "PyAudio",
        # PyAV 19 dropped the metadata_errors argument that faster-whisper's decode_audio passes
        "av<19",
        "faster-whisper==1.2.0",
        "torch",
        "torchaudio",
        "websockets",
        "onnxruntime>=1.17.0,<1.20.0; python_version < '3.10'",
        "onnxruntime>=1.20.0,<2; python_version >= '3.10'",
        "websocket-client",
        "numba",
        "openai-whisper==20250625",
        "kaldialign",
        "soundfile",
        "transformers[torch]<5",
        "tokenizers>=0.20.3,<0.23",
        "librosa",
        "numpy>=1.26.4,<2.5",
        "openvino",
        "openvino-genai",
        "openvino-tokenizers",
        "optimum", 
        "optimum-intel",
        "fastapi",
        "uvicorn",
        "python-multipart",
        # CTranslate2 (faster-whisper's backend) is hard-linked against
        # libcublas.so.12 / libcudnn.so.9 but doesn't declare the matching
        # wheels as runtime deps. torch >=2.12 also dropped the cu12
        # wheels in favor of cu13, so users no longer get cu12 transitively.
        # Without these wheels GPU inference dies at first transcription:
        #   ERROR: Library libcublas.so.12 is not found or cannot be loaded
        # Skip only for CPU-only inference.
        "nvidia-cublas-cu12; sys_platform == 'linux'",
        "nvidia-cudnn-cu12; sys_platform == 'linux'",
    ],
    python_requires=">=3.9"
)
