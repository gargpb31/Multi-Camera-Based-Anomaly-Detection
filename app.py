# =============================================================================
# Multi-Camera Anomaly Detection System
# Authors  : Anshu Kumar [IIT2023107], Sunny Garg [IIT2023108],
#            Divyansh Aggarwal [IIT2023111]
# Institute: Indian Institute of Technology
# =============================================================================
from flask import Flask, request, jsonify, send_from_directory, Response, stream_with_context
import os
import time
import json
from inference import process_dual_video_stream

app = Flask(__name__, static_folder='frontend')
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

MODEL_PATH = 'ckpt.pth'

@app.route('/')
def serve_index():
    return send_from_directory('frontend', 'index.html')

@app.route('/<path:path>')
def serve_static(path):
    return send_from_directory('frontend', path)

@app.route('/predict_dual', methods=['POST'])
def predict_dual():
    if 'video1' not in request.files or 'video2' not in request.files:
        return jsonify({'error': 'Two video files must be provided'}), 400
        
    f1 = request.files['video1']
    f2 = request.files['video2']
    
    t = str(time.time())
    name1 = f"{t}_A_{f1.filename}"
    name2 = f"{t}_B_{f2.filename}"
    
    path1 = os.path.join(UPLOAD_FOLDER, name1)
    path2 = os.path.join(UPLOAD_FOLDER, name2)
    
    f1.save(path1)
    f2.save(path2)
    
    return jsonify({
        'success': True,
        'filename1': name1,
        'filename2': name2,
        'video1_url': f'/uploads/{name1}',
        'video2_url': f'/uploads/{name2}'
    })

@app.route('/stream_dual')
def stream_dual():
    name1 = request.args.get('f1')
    name2 = request.args.get('f2')
    
    path1 = os.path.join(UPLOAD_FOLDER, name1)
    path2 = os.path.join(UPLOAD_FOLDER, name2)

    def generate():
        try:
            for frame_idx, psnr_a, psnr_b, track_data, anomaly_flags in process_dual_video_stream(path1, path2, MODEL_PATH):
                data = json.dumps({
                    'frame': frame_idx, 
                    'psnr_A': psnr_a, 
                    'psnr_B': psnr_b,
                    'track_data': track_data,
                    'anomaly_flags': anomaly_flags
                })
                yield f"data: {data}\n\n"
            
            # Send End-of-Stream token to tell the browser not to Auto-Reconnect
            yield f"data: {json.dumps({'done': True})}\n\n"
        except Exception as e:
            import traceback
            traceback.print_exc()
            yield f"data: {json.dumps({'error': str(e)})}\n\n"
            
    return Response(stream_with_context(generate()), mimetype='text/event-stream')

@app.route('/uploads/<path:filename>')
def serve_upload(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5001)
