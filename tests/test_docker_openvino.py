"""The OpenVINO image must install dependencies for the python that runs it.

Regression test for #626: the published image died at startup with
``ModuleNotFoundError: No module named 'fastapi'`` even though fastapi is in
requirements/server.txt, because the Dockerfile installed with a bare ``pip``
that does not belong to the system ``python3``.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_openvino_dockerfile_installs_with_system_python():
    dockerfile = (ROOT / "docker" / "Dockerfile.openvino").read_text()
    assert "python3-pip" in dockerfile
    assert "python3 -m pip install" in dockerfile
    assert "\nRUN pip install" not in dockerfile
    # The build itself verifies the server's imports, so a broken image
    # cannot be published again.
    assert 'python3 -c "import fastapi, uvicorn"' in dockerfile
    assert 'CMD ["python3", "run_server.py", "--backend", "openvino"]' in dockerfile


def test_server_requirements_include_fastapi():
    requirements = (ROOT / "requirements" / "server.txt").read_text().splitlines()
    assert "fastapi" in requirements
    assert "uvicorn" in requirements
