import importlib


def test_project_dependencies_are_importable():
    for package_name in ("streamlit", "cv2", "numpy", "pandas", "PIL", "pytest"):
        assert importlib.import_module(package_name)


def test_project_modules_are_importable():
    import app
    import coin_detector
    import diff_detector

    assert app is not None
    assert coin_detector is not None
    assert diff_detector is not None
