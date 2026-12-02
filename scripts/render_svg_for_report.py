
import sys, time
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.edge.options import Options

svg_path = Path(r"D:\AI_Project\docs\figures\pipeline_diagram.svg").resolve()
out_path = Path(r"D:\AI_Project\reports\pipeline_diagram_render.png")
out_path.parent.mkdir(parents=True, exist_ok=True)

opts = Options()
opts.add_argument("--headless=new")
opts.add_argument("--force-device-scale-factor=1")
driver = webdriver.Edge(options=opts)
try:
    driver.set_window_size(1400, 900)
    driver.get(svg_path.as_uri())
    time.sleep(1)
    driver.save_screenshot(str(out_path))
finally:
    driver.quit()
