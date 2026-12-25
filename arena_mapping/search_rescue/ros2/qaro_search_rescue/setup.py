from glob import glob

from setuptools import setup

P = "qaro_search_rescue"
NODES = ("coordinator", "driver", "tag_localizer", "slam_localizer", "sim_odometry", "referee")
setup(
    name=P, version="0.1.0", packages=[P],
    data_files=[("share/ament_index/resource_index/packages", ["resource/" + P]), (f"share/{P}", ["package.xml"]),
                (f"share/{P}/launch", glob("launch/*.py")), (f"share/{P}/config", glob("config/*"))],
    install_requires=["setuptools"], zip_safe=True,
    entry_points={"console_scripts": [f"{n} = {P}.{n}:main" for n in NODES]},
)
