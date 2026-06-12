"""
Script to generate README.docx from the README.md content.
Authors: Anshu Kumar [IIT2023107], Sunny Garg [IIT2023108], Divyansh Aggarwal [IIT2023111]
"""
from docx import Document
from docx.shared import Pt, RGBColor, Inches, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
import re

doc = Document()

# ── Page margins ─────────────────────────────────────────────────────────────
section = doc.sections[0]
section.top_margin    = Inches(1)
section.bottom_margin = Inches(1)
section.left_margin   = Inches(1.2)
section.right_margin  = Inches(1.2)

# ── Helper: add a horizontal rule ────────────────────────────────────────────
def add_hr(doc):
    p = doc.add_paragraph()
    pPr = p._p.get_or_add_pPr()
    pBdr = OxmlElement('w:pBdr')
    bottom = OxmlElement('w:bottom')
    bottom.set(qn('w:val'), 'single')
    bottom.set(qn('w:sz'), '6')
    bottom.set(qn('w:space'), '1')
    bottom.set(qn('w:color'), '4F86C6')
    pBdr.append(bottom)
    pPr.append(pBdr)
    return p

# ── Helper: set cell background ──────────────────────────────────────────────
def set_cell_bg(cell, hex_color):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:val'), 'clear')
    shd.set(qn('w:color'), 'auto')
    shd.set(qn('w:fill'), hex_color)
    tcPr.append(shd)

# ─────────────────────────────────────────────────────────────────────────────
# TITLE PAGE
# ─────────────────────────────────────────────────────────────────────────────
title = doc.add_heading('', 0)
run = title.add_run('Multi-Camera Anomaly Detection System')
run.font.size = Pt(24)
run.font.color.rgb = RGBColor(0x1A, 0x5C, 0xA8)
run.bold = True
title.alignment = WD_ALIGN_PARAGRAPH.CENTER

subtitle = doc.add_paragraph()
subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
sr = subtitle.add_run(
    'Real-Time Dual-Camera Video Anomaly Detection using\n'
    'YOLOv8 + ResNet50 ReID + HSTforU Transformer'
)
sr.font.size = Pt(12)
sr.font.color.rgb = RGBColor(0x44, 0x44, 0x44)
sr.italic = True

doc.add_paragraph()

# Author table
auth_table = doc.add_table(rows=4, cols=3)
auth_table.style = 'Table Grid'
headers = ['Name', 'Roll Number', 'Affiliation']
authors = [
    ('Anshu Kumar',       'IIT2023107', 'Indian Institute of Technology'),
    ('Sunny Garg',        'IIT2023108', 'Indian Institute of Technology'),
    ('Divyansh Aggarwal', 'IIT2023111', 'Indian Institute of Technology'),
]
for i, h in enumerate(headers):
    cell = auth_table.rows[0].cells[i]
    cell.text = h
    cell.paragraphs[0].runs[0].bold = True
    cell.paragraphs[0].runs[0].font.size = Pt(11)
    set_cell_bg(cell, '1A5CA8')
    cell.paragraphs[0].runs[0].font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

for r_idx, (name, roll, affil) in enumerate(authors, start=1):
    row = auth_table.rows[r_idx]
    row.cells[0].text = name
    row.cells[1].text = roll
    row.cells[2].text = affil
    bg = 'EAF2FB' if r_idx % 2 == 0 else 'FFFFFF'
    for c in row.cells:
        set_cell_bg(c, bg)
        for para in c.paragraphs:
            for run in para.runs:
                run.font.size = Pt(11)

add_hr(doc)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1 — Project Overview
# ─────────────────────────────────────────────────────────────────────────────
doc.add_heading('1. Project Overview', level=1)
doc.add_paragraph(
    'This system accepts two synchronized video streams from different camera angles and performs:'
)
bullets = [
    ('Object Detection & Tracking', 
     'YOLOv8 detects persons, bicycles, cars, motorcycles, buses, and trucks across both cameras.'),
    ('Cross-Camera Re-Identification (ReID)',
     'A ResNet50 feature extractor with Hungarian-algorithm matching links the same individual/object across two camera views.'),
    ('Anomaly Detection',
     'The HSTforU model reconstructs video frames. Low PSNR scores identify anomalous frames. Vehicle classes in pedestrian-only areas are flagged deterministically.'),
    ('Live Web Dashboard',
     'A Flask-based frontend streams results in real time, displaying bounding boxes, track IDs, class labels, and a live PSNR graph.'),
]
for title_b, desc in bullets:
    p = doc.add_paragraph(style='List Bullet')
    run_b = p.add_run(title_b + ': ')
    run_b.bold = True
    run_b.font.size = Pt(11)
    run_d = p.add_run(desc)
    run_d.font.size = Pt(11)

add_hr(doc)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 — Hardware Requirements
# ─────────────────────────────────────────────────────────────────────────────
doc.add_heading('2. Hardware Requirements', level=1)

hw_table = doc.add_table(rows=6, cols=3)
hw_table.style = 'Table Grid'
hw_headers = ['Component', 'Minimum', 'Recommended']
hw_data = [
    ('CPU',        'Intel Core i5 (8th gen) / AMD Ryzen 5', 'Intel Core i7 / AMD Ryzen 7'),
    ('RAM',        '8 GB',   '16 GB or more'),
    ('GPU',        'Not required (runs on CPU)', 'NVIDIA GPU ≥ 4 GB VRAM (CUDA 11.8+)'),
    ('Disk Space', '5 GB free', '10 GB free'),
    ('OS',         'Windows 10/11, Ubuntu 20.04+, macOS 12+', 'Windows 11 / Ubuntu 22.04'),
]
for i, h in enumerate(hw_headers):
    cell = hw_table.rows[0].cells[i]
    cell.text = h
    cell.paragraphs[0].runs[0].bold = True
    cell.paragraphs[0].runs[0].font.size = Pt(10)
    set_cell_bg(cell, '2E86AB')
    cell.paragraphs[0].runs[0].font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

for r_idx, row_data in enumerate(hw_data, start=1):
    row = hw_table.rows[r_idx]
    for c_idx, val in enumerate(row_data):
        row.cells[c_idx].text = val
        bg = 'F0F8FF' if r_idx % 2 == 0 else 'FFFFFF'
        set_cell_bg(row.cells[c_idx], bg)
        for para in row.cells[c_idx].paragraphs:
            for run in para.runs:
                run.font.size = Pt(10)

doc.add_paragraph()
note = doc.add_paragraph()
nr = note.add_run('Note: ')
nr.bold = True
nr.font.color.rgb = RGBColor(0xC0, 0x39, 0x2B)
note.add_run('GPU acceleration is strongly recommended for real-time performance. On CPU, processing will be significantly slower.')

add_hr(doc)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3 — Software Requirements
# ─────────────────────────────────────────────────────────────────────────────
doc.add_heading('3. Software Requirements', level=1)

sw_table = doc.add_table(rows=5, cols=3)
sw_table.style = 'Table Grid'
sw_headers = ['Software', 'Version', 'Notes']
sw_data = [
    ('Python',       '3.8 – 3.10',   'Do NOT use Python 3.11+ (PyTorch compatibility)'),
    ('pip',          'Latest',        'Comes with Python'),
    ('CUDA Toolkit', '11.8 (GPU)',    'Download from nvidia.com — skip if CPU only'),
    ('cuDNN',        'Matching CUDA', 'Required only for GPU training'),
]
for i, h in enumerate(sw_headers):
    cell = sw_table.rows[0].cells[i]
    cell.text = h
    cell.paragraphs[0].runs[0].bold = True
    set_cell_bg(cell, '2E86AB')
    cell.paragraphs[0].runs[0].font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

for r_idx, row_data in enumerate(sw_data, start=1):
    for c_idx, val in enumerate(row_data):
        sw_table.rows[r_idx].cells[c_idx].text = val
        bg = 'F0F8FF' if r_idx % 2 == 0 else 'FFFFFF'
        set_cell_bg(sw_table.rows[r_idx].cells[c_idx], bg)

doc.add_paragraph()
doc.add_heading('Python Package Dependencies', level=2)

pkg_table = doc.add_table(rows=14, cols=3)
pkg_table.style = 'Table Grid'
pkg_data = [
    ('Package',              'Version',   'Purpose'),
    ('flask',                '≥ 2.3',     'Web server'),
    ('torch',                '≥ 2.0',     'Deep learning framework'),
    ('torchvision',          '≥ 0.15',    'Image transforms & ResNet50'),
    ('opencv-python',        '≥ 4.8',     'Video capture & image processing'),
    ('ultralytics',          '≥ 8.0',     'YOLOv8 detection & tracking'),
    ('Pillow',               '≥ 10.0',    'Image I/O'),
    ('numpy',                '≥ 1.24',    'Numerical operations'),
    ('scipy',                '≥ 1.10',    'Hungarian algorithm (optional but recommended)'),
    ('mmcv',                 '1.7.1',     'Multi-modal computer vision utilities'),
    ('yacs',                 '≥ 0.1.8',   'Configuration management'),
    ('timm',                 '≥ 0.9',     'PyTorch image models'),
    ('gdown',                '≥ 4.7',     'Google Drive download utility'),
]
for r_idx, row_data in enumerate(pkg_data):
    for c_idx, val in enumerate(row_data):
        cell = pkg_table.rows[r_idx].cells[c_idx]
        cell.text = val
        if r_idx == 0:
            cell.paragraphs[0].runs[0].bold = True
            set_cell_bg(cell, '2E86AB')
            cell.paragraphs[0].runs[0].font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        else:
            bg = 'F0F8FF' if r_idx % 2 == 0 else 'FFFFFF'
            set_cell_bg(cell, bg)

add_hr(doc)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4 — Directory Structure
# ─────────────────────────────────────────────────────────────────────────────
doc.add_heading('4. Directory Structure', level=1)

dir_struct = """\
software/
├── app.py                     Flask web server entry point
├── inference.py               HSTforU inference + anomaly scoring
├── tracking.py                YOLOv8 tracking + ReID module
├── ckpt.pth                   Pre-trained HSTforU checkpoint (~525 MB)
├── yolov8n.pt                 YOLOv8-nano weights (~6 MB)
├── README.md / README.docx    Documentation
├── requirements.txt           Python dependencies
├── frontend/
│   └── index.html             Web UI (single-page app)
├── uploads/                   Uploaded video files (auto-created)
└── HSTforU/
    ├── train.py               Model training script
    ├── test.py                Model evaluation script
    ├── configs/               YAML configuration files
    ├── models/                Encoder / Decoder / Temporal modules
    ├── utils/                 PSNR, logging, optimiser utilities
    └── datasets/              Dataset loaders"""

code_p = doc.add_paragraph()
code_r = code_p.add_run(dir_struct)
code_r.font.name = 'Courier New'
code_r.font.size = Pt(9)

add_hr(doc)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5 — Step-by-Step Installation
# ─────────────────────────────────────────────────────────────────────────────
doc.add_heading('5. Step-by-Step Installation', level=1)

steps = [
    (
        'Step 1 — Install Python 3.9',
        [
            '1. Download Python 3.9 from https://www.python.org/downloads/release/python-3913/',
            '2. During installation, check ✅ "Add Python to PATH".',
            '3. Verify installation by running:',
        ],
        'python --version',
        'Expected output: Python 3.9.x'
    ),
    (
        'Step 2 — Obtain the Source Code',
        [
            'If you received the code as a ZIP file:',
            '   Extract the ZIP to a folder, e.g., C:\\Users\\<YourName>\\software\\',
            'If using Git:',
        ],
        'git clone <repository-url>\ncd software',
        None
    ),
    (
        'Step 3 — Create a Virtual Environment',
        ['Open Command Prompt or PowerShell inside the software/ directory:'],
        'python -m venv venv',
        None
    ),
    (
        'Step 3b — Activate the Virtual Environment',
        ['Windows (Command Prompt):'],
        r'venv\Scripts\activate',
        'You should see (venv) at the start of your prompt.'
    ),
    (
        'Step 4A — Install PyTorch (GPU — Recommended)',
        ['For NVIDIA GPU with CUDA 11.8:'],
        'pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118',
        None
    ),
    (
        'Step 4B — Install PyTorch (CPU Only)',
        ['If no GPU is available:'],
        'pip install torch torchvision torchaudio',
        None
    ),
    (
        'Step 5 — Install All Other Dependencies',
        ['Run the following command:'],
        'pip install flask ultralytics opencv-python Pillow numpy scipy yacs timm gdown\npip install mmcv==1.7.1',
        'Or simply: pip install -r requirements.txt'
    ),
    (
        'Step 6 — Verify Model Checkpoint',
        ['Confirm ckpt.pth (~525 MB) is in the software/ directory:'],
        'dir ckpt.pth',
        'If missing, contact the project authors or your course instructor.'
    ),
]

for step_title, desc_lines, code, note in steps:
    doc.add_heading(step_title, level=2)
    for line in desc_lines:
        p = doc.add_paragraph(line)
        p.paragraph_format.space_after = Pt(2)

    code_p = doc.add_paragraph()
    cr = code_p.add_run(code)
    cr.font.name = 'Courier New'
    cr.font.size = Pt(9)
    cr.font.color.rgb = RGBColor(0x17, 0x56, 0x20)

    if note:
        np_ = doc.add_paragraph()
        nr2 = np_.add_run('Note: ')
        nr2.bold = True
        np_.add_run(note)

add_hr(doc)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6 — Running the Application
# ─────────────────────────────────────────────────────────────────────────────
doc.add_heading('6. Running the Application', level=1)

run_steps = [
    ('Step 1 — Activate Virtual Environment', r'venv\Scripts\activate'),
    ('Step 2 — Launch the Flask Server',      'python app.py'),
]
for rs_title, rs_code in run_steps:
    doc.add_heading(rs_title, level=2)
    p = doc.add_paragraph()
    r = p.add_run(rs_code)
    r.font.name = 'Courier New'
    r.font.size  = Pt(10)
    r.font.color.rgb = RGBColor(0x17, 0x56, 0x20)

doc.add_paragraph('Expected console output:')
exp_p = doc.add_paragraph()
exp_r = exp_p.add_run(' * Running on http://0.0.0.0:5000\n * Debug mode: on')
exp_r.font.name = 'Courier New'
exp_r.font.size = Pt(9)
exp_r.font.color.rgb = RGBColor(0x44, 0x44, 0x44)

doc.add_heading('Step 3 — Open the Web Interface', level=2)
doc.add_paragraph('Open your browser and navigate to:')
url_p = doc.add_paragraph()
url_r = url_p.add_run('http://localhost:5000')
url_r.font.name = 'Courier New'
url_r.bold = True
url_r.font.size = Pt(11)
url_r.font.color.rgb = RGBColor(0x1A, 0x5C, 0xA8)

add_hr(doc)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7 — Using the Web Interface
# ─────────────────────────────────────────────────────────────────────────────
doc.add_heading('7. Using the Web Interface', level=1)
ui_steps = [
    'Upload Two Videos — Click "Choose File" for Camera A and Camera B and select your .mp4 / .avi video files.',
    'Start Analysis — Click the "Analyze" button.',
    'View Results — Watch the live PSNR graph update in real time. Bounding boxes on the video thumbnails show tracked objects, class labels, and track IDs.',
    'Anomaly Flags — Objects in VEHICLE_CLASSES (bicycle, car, motorcycle, bus, truck) detected in pedestrian-only areas will be flagged as anomalous with a red bounding box.',
]
for i, s in enumerate(ui_steps, start=1):
    p = doc.add_paragraph(style='List Number')
    p.add_run(s).font.size = Pt(11)

add_hr(doc)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 8 — Module Descriptions
# ─────────────────────────────────────────────────────────────────────────────
doc.add_heading('8. Module Descriptions', level=1)

modules = [
    ('app.py — Flask Web Server', [
        'Handles file uploads via /predict_dual (POST).',
        'Streams inference results as Server-Sent Events (SSE) via /stream_dual (GET).',
        'Serves the frontend from the frontend/ directory.',
    ]),
    ('inference.py — HSTforU Inference Engine', [
        'Loads the HSTforU transformer model from ckpt.pth.',
        'Processes dual video frames in a sliding window of 5 frames.',
        'Computes global PSNR for the live chart.',
        'Applies class-based anomaly detection (vehicles in pedestrian zones).',
        'Implements AdaptiveAnomalyScorer for z-score based statistical thresholding.',
    ]),
    ('tracking.py — Multi-Camera Tracker', [
        'Runs YOLOv8 detection on both camera frames.',
        'Extracts ResNet50 appearance embeddings from each detected box.',
        'Uses the Hungarian algorithm to find optimal 1:1 cross-camera ReID matches.',
        'Assigns stable track IDs shared across both camera views.',
    ]),
    ('HSTforU/ — Anomaly Detection Model', [
        'Architecture: Hybrid Spatial-Temporal Transformer for unsupervised anomaly detection.',
        'Encoder: PVT v2 (Pyramid Vision Transformer).',
        'Decoder: U-Net style convolutional decoder.',
        'Temporal module: TimeSformer-inspired temporal attention.',
        'Training datasets supported: UCSD Ped2, CUHK Avenue, ShanghaiTech.',
    ]),
]
for mod_title, mod_bullets in modules:
    doc.add_heading(mod_title, level=2)
    for b in mod_bullets:
        p = doc.add_paragraph(b, style='List Bullet')
        p.runs[0].font.size = Pt(11)

add_hr(doc)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 9 — Troubleshooting
# ─────────────────────────────────────────────────────────────────────────────
doc.add_heading('9. Troubleshooting', level=1)

ts_data = [
    ('Problem', 'Solution'),
    ("ModuleNotFoundError: No module named 'flask'",       'Run: pip install flask'),
    ("ModuleNotFoundError: No module named 'ultralytics'", 'Run: pip install ultralytics'),
    ("ModuleNotFoundError: No module named 'mmcv'",        'Run: pip install mmcv==1.7.1'),
    ('CUDA out of memory',                                  'Reduce video resolution or switch to CPU'),
    ('FileNotFoundError: ckpt.pth',                        'Place the checkpoint in the software/ root directory'),
    ('Port 5000 already in use',                           'Change port in app.py: app.run(port=5001)'),
    ('Slow processing on CPU',                              'Expected behavior; GPU acceleration recommended'),
    ('scipy not found warning',                             'Run: pip install scipy to enable optimal ReID matching'),
    ('Videos not loading in browser',                      'Use .mp4 files encoded with H.264 codec'),
]

ts_table = doc.add_table(rows=len(ts_data), cols=2)
ts_table.style = 'Table Grid'
for r_idx, (prob, sol) in enumerate(ts_data):
    ts_table.rows[r_idx].cells[0].text = prob
    ts_table.rows[r_idx].cells[1].text = sol
    if r_idx == 0:
        for c in ts_table.rows[r_idx].cells:
            c.paragraphs[0].runs[0].bold = True
            set_cell_bg(c, '2E86AB')
            c.paragraphs[0].runs[0].font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    else:
        bg = 'FFF8E1' if r_idx % 2 == 0 else 'FFFFFF'
        for c in ts_table.rows[r_idx].cells:
            set_cell_bg(c, bg)
            for para in c.paragraphs:
                for run in para.runs:
                    run.font.size = Pt(10)

add_hr(doc)

# ─────────────────────────────────────────────────────────────────────────────
# QUICK START SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
doc.add_heading('Quick Start Summary', level=1)

qs_code = r"""# 1. Navigate to project directory
cd path\to\software

# 2. Activate virtual environment (Windows)
venv\Scripts\activate

# 3. Install dependencies (first time only)
pip install torch torchvision flask ultralytics opencv-python Pillow numpy scipy yacs timm
pip install mmcv==1.7.1

# 4. Run the application
python app.py

# 5. Open in browser
# http://localhost:5000"""

qs_p = doc.add_paragraph()
qsr = qs_p.add_run(qs_code)
qsr.font.name = 'Courier New'
qsr.font.size = Pt(9)
qsr.font.color.rgb = RGBColor(0x17, 0x56, 0x20)

# ── Footer ───────────────────────────────────────────────────────────────────
doc.add_paragraph()
footer_p = doc.add_paragraph()
footer_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
fr = footer_p.add_run(
    'Indian Institute of Technology — Computer Science & Engineering\n'
    'Authors: Anshu Kumar [IIT2023107]  |  Sunny Garg [IIT2023108]  |  Divyansh Aggarwal [IIT2023111]'
)
fr.font.size = Pt(9)
fr.font.color.rgb = RGBColor(0x66, 0x66, 0x66)
fr.italic = True

# ── Save ─────────────────────────────────────────────────────────────────────
doc.save('README.docx')
print("README.docx generated successfully!")
