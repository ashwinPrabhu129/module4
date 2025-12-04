import os
import cv2
import numpy as np
import base64
from flask import Flask, render_template, jsonify, redirect, url_for

app = Flask(__name__)
BASE_PATH = os.path.dirname(os.path.abspath(__file__))
IMG_DIR = os.path.join(BASE_PATH, 'static', 'images')

class PanoramaEngine:
    def _img_to_b64(self, img_array):
        if img_array is None: return ""
        success, buffer = cv2.imencode('.jpeg', img_array)
        if not success: return ""
        return base64.b64encode(buffer).decode('utf-8')

    def _resize(self, img, width=800):
        if img is None: return None
        h, w = img.shape[:2]
        factor = width / w
        return cv2.resize(img, (width, int(h * factor)), interpolation=cv2.INTER_LINEAR)

    def _trim_black_edges(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            c = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(c)
            return image[y:y+h, x:x+w]
        return image

    def analyze_keypoints(self):
        target_file = os.path.join(IMG_DIR, '2.jpeg')
        img = cv2.imread(target_file)
        
        if img is None:
            return None, None, 0, 0, "File '2.jpeg' not found."

        work_img = self._resize(img, 600)
        gray = cv2.cvtColor(work_img, cv2.COLOR_BGR2GRAY)

        sigma = 1.6
        k = np.sqrt(2)
        
        blur_a = cv2.GaussianBlur(gray, (0, 0), sigma)
        blur_b = cv2.GaussianBlur(gray, (0, 0), sigma * k)
        diff = cv2.absdiff(blur_a, blur_b)

        norm_diff = cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        mask = cv2.adaptiveThreshold(norm_diff, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                     cv2.THRESH_BINARY, 11, -2)

        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        manual_kps = []
        
        for cnt in contours:
            if 3 < cv2.contourArea(cnt) < 500:
                M = cv2.moments(cnt)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    manual_kps.append(cv2.KeyPoint(float(cx), float(cy), 10))

        img_manual = cv2.drawKeypoints(work_img, manual_kps, None, color=(0, 255, 0), 
                                      flags=cv2.DrawMatchesFlags_DRAW_RICH_KEYPOINTS)

        sift = cv2.SIFT_create()
        std_kps, _ = sift.detectAndCompute(gray, None)
        img_std = cv2.drawKeypoints(work_img, std_kps, None, color=(0, 0, 255))

        return img_manual, img_std, len(manual_kps), len(std_kps), None

    def stitch_pair(self, base_img, next_img):
        sift = cv2.SIFT_create()
        kp1, des1 = sift.detectAndCompute(next_img, None)
        kp2, des2 = sift.detectAndCompute(base_img, None)

        bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
        matches = bf.match(des1, des2)
        
        matches = sorted(matches, key=lambda x: x.distance)

        if len(matches) < 4:
            return base_img

        good_matches = matches[:int(len(matches)*0.5)]

        src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

        H, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 4.0)
        
        if H is None: return base_img

        h1, w1 = base_img.shape[:2]
        h2, w2 = next_img.shape[:2]

        corners_next = np.float32([[0, 0], [0, h2], [w2, h2], [w2, 0]]).reshape(-1, 1, 2)
        corners_next_trans = cv2.perspectiveTransform(corners_next, H)
        corners_base = np.float32([[0, 0], [0, h1], [w1, h1], [w1, 0]]).reshape(-1, 1, 2)

        all_pts = np.concatenate((corners_base, corners_next_trans), axis=0)
        
        [x_min, y_min] = np.int32(all_pts.min(axis=0).flatten() - 0.5)
        [x_max, y_max] = np.int32(all_pts.max(axis=0).flatten() + 0.5)

        if max(x_max - x_min, y_max - y_min) > 4000:
            return base_img

        trans_matrix = np.array([[1, 0, -x_min], [0, 1, -y_min], [0, 0, 1]])

        warped_next = cv2.warpPerspective(next_img, trans_matrix.dot(H), 
                                         (x_max - x_min, y_max - y_min))
        
        warped_base = cv2.warpPerspective(base_img, trans_matrix, 
                                         (x_max - x_min, y_max - y_min))

        final_composite = cv2.max(warped_base, warped_next)
        
        return self._trim_black_edges(final_composite)

    def create_panorama(self):
        file_sequence = ['1.jpeg', '2.jpeg', '3.jpeg', '4.jpeg']
        frames = []
        
        for f in file_sequence:
            path = os.path.join(IMG_DIR, f)
            loaded = cv2.imread(path)
            if loaded is not None:
                frames.append(self._resize(loaded, 600))
        
        if not frames:
            return None, "No images found."

        try:
            ver = int(cv2.__version__.split('.')[0])
            mode = 1 if ver >= 4 else False
            factory = cv2.Stitcher_create(mode) if ver >= 4 else cv2.createStitcher(mode)
            
            status, pano = factory.stitch(frames)
            if status == cv2.Stitcher_OK:
                return pano, None
        except Exception:
            pass

        try:
            current_pano = frames[0]
            for i in range(1, len(frames)):
                current_pano = self.stitch_pair(current_pano, frames[i])
            return current_pano, None
        except Exception as e:
            return None, str(e)

engine = PanoramaEngine()

@app.route('/')
def landing():
    return redirect(url_for('dashboard'))

@app.route('/assignment4')
def dashboard():
    return render_template('assignment4.html')

@app.route('/assignment4/process_mosaic', methods=['POST'])
def api_mosaic():
    result_img, err = engine.create_panorama()
    
    if err:
        return jsonify({'status': 'failed', 'message': err})

    ref_path = os.path.join(IMG_DIR, 'pano.jpeg')
    ref_img = cv2.imread(ref_path)
    ref_b64 = engine._img_to_b64(engine._resize(ref_img, 600))

    return jsonify({
        'status': 'ok',
        'mosaic_data': engine._img_to_b64(result_img),
        'reference_data': ref_b64
    })

@app.route('/assignment4/analyze_features', methods=['POST'])
def api_features():
    man_img, std_img, man_count, std_count, err = engine.analyze_keypoints()
    
    if err:
        return jsonify({'status': 'failed', 'message': err})

    return jsonify({
        'status': 'ok',
        'manual_view': engine._img_to_b64(man_img),
        'standard_view': engine._img_to_b64(std_img),
        'manual_metrics': man_count,
        'standard_metrics': std_count
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)