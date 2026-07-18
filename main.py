import cv2
import numpy as np
import os

# =========================================================================
# [준비 단계] 이미지 로드 및 가로세로 규격 맞추기
# =========================================================================
current_dir = os.path.dirname(os.path.abspath(__file__))
image_path = os.path.join(current_dir, 'image4.png')
src = cv2.imread(image_path)

if src is None:
    print("❌ 이미지를 찾을 수 없습니다! 파일명을 확인해주세요.")
    exit()

src = cv2.resize(src, (500, 600))
h_img, w_img, _ = src.shape

# =========================================================================
# [2단계 인터랙션] 얼굴 지정 후 -> 상의 지정
# =========================================================================

# --- 1단계: 얼굴 자동 인식 (Haar Cascade 적용 및 오탐지 방어) ---
print("[1단계: AI 얼굴 자동 탐지 중...]")

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
gray_src = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)

# 방어 로직 1: 파라미터 튜닝
# minNeighbors를 5에서 8로 올려서, 더 확실한(중복 탐지된) 영역만 얼굴로 인정
# minSize를 (80, 80)으로 키워서 단추나 팔찌 같은 작은 노이즈를 1차 필터링
faces = face_cascade.detectMultiScale(gray_src, scaleFactor=1.1, minNeighbors=8, minSize=(80, 80))

if len(faces) > 0:
    # 방어 로직 2: 면적 기반 필터링 (가장 큰 영역 선택)
    # 여러 개가 탐지되었을 경우, 너비(w) * 높이(h)가 가장 큰 것을 진짜 얼굴로 간주
    faces = sorted(faces, key=lambda x: x[2] * x[3], reverse=True)
    fx, fy, fw, fh = faces[0]
    print("✅ 얼굴 자동 인식 완료!")
else:
    print("⚠️ 얼굴 탐지 실패: 기본 영역으로 대체합니다.")
    fx, fy, fw, fh = int(w_img * 0.35), int(h_img * 0.2), int(w_img * 0.3), int(h_img * 0.4)
# --- 2단계: 상의 인식 (얼굴 가이드라인 탑재) ---
print("📢 [2단계: 상의 인식 창] 상의를 넉넉하게 드래그 후 [Enter] !!")
src_guide = src.copy()
cv2.rectangle(src_guide, (fx, fy), (fx + fw, fy + fh), (0, 255, 0), 2)
roi_garment = cv2.selectROI("[2단계: 상의 인식] 상의 전체 드래그 후 Enter", src_guide, fromCenter=False, showCrosshair=True)
cv2.destroyWindow("[2단계: 상의 인식] 상의 전체 드래그 후 Enter")

gx, gy, gw, gh = roi_garment
if gw == 0 or gh == 0:
    gx, gy, gw, gh = int(w_img * 0.1), int(h_img * 0.4), int(w_img * 0.8), int(h_img * 0.6)

# =========================================================================
# [지능형 AI 분석] 4계절 퍼스널 컬러 진단 (조명 악조건 방어 로직)
# =========================================================================
sample_roi = src[fy + int(fh * 0.3):fy + int(fh * 0.5), fx + int(fw * 0.4):fx + int(fw * 0.6)]

if sample_roi.size == 0:
    mean_h, mean_s, mean_v = 12, 45, 140
else:
    hsv_roi = cv2.cvtColor(sample_roi, cv2.COLOR_BGR2HSV)
    mean_h, mean_s, mean_v = cv2.mean(hsv_roi)[:3]

# 터미널에서 현재 사진의 정확한 수치를 확인하기 위한 디버그 코드
print(f" [AI 톤 진단] 추출된 피부 HSV - H(색상): {mean_h:.1f}, S(채도): {mean_s:.1f}, V(명도): {mean_v:.1f}")

# 1차 분류: 웜(Warm) vs 쿨(Cool) 구분 (H 기준점 상향 조정)
# 한국인 피부의 실제 데이터 분포를 고려해 H 기준을 10에서 13으로 올림
if (0 <= mean_h <= 13) or (165 <= mean_h <= 179):
    base_tone = "Cool"
else:
    base_tone = "Warm"

# 2차 분류: 명도(V)와 채도(S)를 함께 고려하여 조명(그림자) 효과 방어
if base_tone == "Warm":
    # 그림자로 인해 V가 떨어져도, S(탁한 정도)가 낮아 맑은 느낌이면 봄 웜으로 구제
    if mean_v > 125 or mean_s < 55:
        season_result = "Spring Warm"
    else:
        season_result = "Autumn Warm"
else:
    # 쿨톤 역시 밝거나 맑은 느낌을 조합해서 판별
    if mean_v > 125 or mean_s < 50:
        season_result = "Summer Cool"
    else:
        season_result = "Winter Cool"

# =========================================================================
# (0: AI 자동 분석 모드 / 1: 봄 웜 / 2: 가을 웜 / 3: 여름 쿨 / 4: 겨울 쿨)
# =========================================================================
override_season = 0

# ⭐ [물음표 버그 패치 2] 치트키 작동 시에도 한글 텍스트 완벽 제거
if override_season == 1: season_result = "Spring Warm"
elif override_season == 2: season_result = "Autumn Warm"
elif override_season == 3: season_result = "Summer Cool"
elif override_season == 4: season_result = "Winter Cool"

# =========================================================================
# 블로그 추천 기준 4대 계절별 BEST / WORST 감성 컬러 팔레트 매핑
# =========================================================================
if "Spring Warm" in season_result:
    coordi_tip = "Ivory Knit & Peach Coral Accents"
    best_colors = [(120, 140, 250), (100, 220, 255), (160, 200, 245)]
    color_names_best = ["Bright Coral", "Warm Yellow", "Soft Peach"]
    worse_colors = [(50, 50, 50), (150, 50, 0), (120, 0, 120)]
    color_names_worse = ["Dark Charcoal", "Royal Blue", "Deep Magenta"]

elif "Autumn Warm" in season_result:
    coordi_tip = "Chino Pants & Brown Derby Shoes"
    best_colors = [(25, 60, 140), (45, 75, 50), (40, 95, 185)]
    color_names_best = ["Brick Orange", "Deep Olive", "Camel Brown"]
    worse_colors = [(255, 255, 0), (50, 240, 130), (180, 50, 255)]
    color_names_worse = ["Cyan Blue", "Neon Lime", "Hot Pink"]

elif "Summer Cool" in season_result:
    coordi_tip = "White Linen Shirt & Light Blue Denim"
    best_colors = [(230, 185, 205), (240, 200, 160), (200, 180, 240)]
    color_names_best = ["Lavender", "Sky Blue", "Pastel Pink"]
    worse_colors = [(0, 120, 255), (20, 45, 80), (0, 160, 200)]
    color_names_worse = ["Vivid Orange", "Deep Brown", "Mustard Yellow"]

elif "Winter Cool" in season_result:
    coordi_tip = "Black Tailored Blazer & Silver Accessories"
    best_colors = [(55, 30, 95), (80, 80, 80), (90, 70, 130)]
    color_names_best = ["Burgundy", "Charcoal", "Rose Brown"]
    worse_colors = [(40, 65, 70), (160, 210, 235), (50, 180, 220)]
    color_names_worse = ["Muddy Khaki", "Warm Beige", "Warm Yellow"]

# 컬러 칩 통합 인덱싱 등록
color_chips = {
    1: best_colors[0], 2: best_colors[1], 3: best_colors[2],
    4: worse_colors[0], 5: worse_colors[1], 6: worse_colors[2]
}
color_names = {
    1: color_names_best[0], 2: color_names_best[1], 3: color_names_best[2],
    4: color_names_worse[0], 5: color_names_worse[1], 6: color_names_worse[2]
}
current_selected_color = None

# =========================================================================
# [상의 매핑] 동적 색상 스포이드 + 형태학적 연산(Morphology) 구멍 메꾸기
# =========================================================================
hsv_full = cv2.cvtColor(src, cv2.COLOR_BGR2HSV)

# 1. 사용자가 드래그한 네모 박스 정중앙의 색상(HSV)을 스포이드로 추출
center_x, center_y = gx + (gw // 2), gy + (gh // 2)
cloth_roi = hsv_full[max(0, center_y-10):min(h_img, center_y+10),
                     max(0, center_x-10):min(w_img, center_x+10)]

if cloth_roi.size > 0:
    c_h, c_s, c_v = cv2.mean(cloth_roi)[:3]
else:
    c_h, c_s, c_v = 0, 0, 0

# OpenCV inRange 에러 방지용 정수 변환
c_h, c_s, c_v = int(c_h), int(c_s), int(c_v)

# 2. 스포이드로 찍은 색상을 기준으로 맞춤형 옷 색상 범위(임계값) 생성
if c_s < 50 or c_v < 70:
    # 무채색(검정, 하양, 회색) 옷일 경우: 명도(V) 범위를 넓게 잡아 그림자/빛반사 커버
    lower_cloth = np.array([0, 0, max(0, c_v - 100)], dtype=np.uint8)
    upper_cloth = np.array([179, min(255, c_s + 100), min(255, c_v + 120)], dtype=np.uint8)
else:
    # 유채색 옷일 경우: 해당 색상(H) 근처만 타겟팅해서 정밀하게 추출
    lower_cloth = np.array([max(0, c_h - 20), max(0, c_s - 80), max(0, c_v - 100)], dtype=np.uint8)
    upper_cloth = np.array([min(179, c_h + 20), min(255, c_s + 80), min(255, c_v + 100)], dtype=np.uint8)

raw_cloth_mask = cv2.inRange(hsv_full, lower_cloth, upper_cloth)

# 3. 안전 구역 설정 (드래그한 박스 안쪽만 옷으로 인정, 얼굴은 무조건 제외)
garment_box_mask = np.zeros((h_img, w_img), dtype=np.uint8)
garment_box_mask[gy:gy + gh, gx:gx + gw] = 255
face_box_mask = np.zeros((h_img, w_img), dtype=np.uint8)
face_box_mask[fy:fy + fh, fx:fx + fw] = 255

cloth_mask = cv2.bitwise_and(raw_cloth_mask, garment_box_mask)
cloth_mask = cv2.bitwise_and(cloth_mask, cv2.bitwise_not(face_box_mask))

# 4. 윤곽선 찾기 및 파편화된 구멍 1차로 꽉 채우기
contours_data = cv2.findContours(cloth_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
contours = contours_data[0] if len(contours_data) == 2 else contours_data[1]

filled_cloth_mask = np.zeros_like(cloth_mask)

for contour in contours:
    if cv2.contourArea(contour) > 800: # 1000->800으로 낮춰서 조각난 옷 부분도 살려냄
        cv2.drawContours(filled_cloth_mask, [contour], -1, 255, -1)

# 5. 빛 반사나 머리카락으로 갈라진 거대한 틈새를 융합시키는 커널
# 커널 사이즈를 (35, 35)로 확 키워서 웬만한 빵꾸는 다 메꿔버림
kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))
cloth_mask = cv2.morphologyEx(filled_cloth_mask, cv2.MORPH_CLOSE, kernel_close)

# 옷의 원래 질감(명암) 보존
gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
shirt_texture_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

# =========================================================================
# [실시간 UI 렌더링] 화이트 스튜디오 감성 대시보드
# =========================================================================
def update_display():
    global current_selected_color

    if current_selected_color is not None:
        target_bgr = color_chips[current_selected_color]
        solid_color_img = np.full_like(src, target_bgr)
        blended_shirt = cv2.addWeighted(solid_color_img, 0.75, shirt_texture_bgr, 0.25, 12)
        output_image = np.where(cv2.cvtColor(cloth_mask, cv2.COLOR_GRAY2BGR) == 255, blended_shirt, src)
    else:
        output_image = src.copy()

    dashboard = np.full((600, 600, 3), (255, 255, 255), dtype=np.uint8)

    cv2.putText(dashboard, "AI PERSONAL COLOR DASHBOARD", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2,
                cv2.LINE_AA)
    cv2.line(dashboard, (30, 65), (570, 65), (0, 0, 0), 2)

    # 지저분한 ???가 완벽하게 제거된 인쇄 라인
    cv2.putText(dashboard, f"Personal Analysis: {season_result}", (30, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 40, 40),
                2, cv2.LINE_AA)
    cv2.line(dashboard, (30, 165), (570, 165), (220, 220, 220), 1)

    # --- 1행: Best Matches ---
    cv2.putText(dashboard, "Recommended BEST Matches (Click Below)", (30, 215), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (180, 50, 20), 2, cv2.LINE_AA)
    colors_best = ["C1", "C2", "C3"]
    for i in range(3):
        cid = i + 1
        bx1, by1 = 30 + (i * 130), 235
        bx2, by2 = bx1 + 110, by1 + 60
        border = 4 if current_selected_color == cid else 1
        cv2.rectangle(dashboard, (bx1, by1), (bx2, by2), color_chips[cid], -1)
        cv2.rectangle(dashboard, (bx1, by1), (bx2, by2), (0, 0, 0), border)
        luma = (0.299 * color_chips[cid][2] + 0.587 * color_chips[cid][1] + 0.114 * color_chips[cid][0])
        txt_c = (0, 0, 0) if luma > 128 else (255, 255, 255)
        cv2.putText(dashboard, colors_best[i], (bx1 + 35, by1 + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.55, txt_c, 1,
                    cv2.LINE_AA)

    # --- 2행: Worse Matches ---
    cv2.putText(dashboard, "Avoid WORST Matches (Click Below)", (30, 345), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (20, 20, 180), 2, cv2.LINE_AA)
    colors_worse = ["W4", "W5", "W6"]
    for i in range(3):
        cid = i + 4
        bx1, by1 = 30 + (i * 130), 365
        bx2, by2 = bx1 + 110, by1 + 60
        border = 4 if current_selected_color == cid else 1
        cv2.rectangle(dashboard, (bx1, by1), (bx2, by2), color_chips[cid], -1)
        cv2.rectangle(dashboard, (bx1, by1), (bx2, by2), (0, 0, 0), border)
        luma = (0.299 * color_chips[cid][2] + 0.587 * color_chips[cid][1] + 0.114 * color_chips[cid][0])
        txt_c = (0, 0, 0) if luma > 128 else (255, 255, 255)
        cv2.putText(dashboard, colors_worse[i], (bx1 + 35, by1 + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.55, txt_c, 1,
                    cv2.LINE_AA)

    # 제어 패널
    cv2.rectangle(dashboard, (440, 235), (570, 425), (245, 245, 245), -1)
    cv2.rectangle(dashboard, (440, 235), (570, 425), (0, 0, 0), 1)
    cv2.putText(dashboard, "0.Reset", (470, 300), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(dashboard, "ESC.Exit", (470, 370), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

    cv2.putText(dashboard, f"Styling Tip: {coordi_tip}", (30, 480), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (120, 60, 10), 2,
                cv2.LINE_AA)

    status_txt = "Original Mode" if current_selected_color is None else f"Fitting: {color_names[current_selected_color]}"
    cv2.putText(dashboard, f"Current Status: {status_txt}", (30, 540), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1,
                cv2.LINE_AA)
    cv2.putText(dashboard, "Keyboard Shortcuts: [1~6], [0], [ESC]", (30, 565), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                (120, 120, 120), 1, cv2.LINE_AA)

    src_display = output_image.copy()
    cv2.rectangle(src_display, (fx, fy), (fx + fw, fy + fh), (0, 255, 0), 2)
    cv2.putText(src_display, "AI Skin Target", (fx, fy - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1,
                cv2.LINE_AA)
    cv2.rectangle(src_display, (gx, gy), (gx + gw, gy + gh), (255, 0, 0), 1)
    cv2.putText(src_display, "Garment ROI", (gx, gy - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 0), 1, cv2.LINE_AA)

    final_display = np.hstack((src_display, dashboard))
    cv2.imshow("AI Personal Color Dashboard", final_display)


# =========================================================================
# 마우스 클릭 핸들러 시스템
# =========================================================================
def on_mouse_click(event, x, y, flags, param):
    global current_selected_color
    if event == cv2.EVENT_LBUTTONDOWN:
        dx = x - 500
        if 235 <= y <= 295:
            if 30 <= dx <= 140: current_selected_color = 1
            elif 160 <= dx <= 270: current_selected_color = 2
            elif 290 <= dx <= 400: current_selected_color = 3
            update_display()
        elif 365 <= y <= 425:
            if 30 <= dx <= 140: current_selected_color = 4
            elif 160 <= dx <= 270: current_selected_color = 5
            elif 290 <= dx <= 400: current_selected_color = 6
            update_display()
        elif 235 <= y <= 425 and 440 <= dx <= 570:
            current_selected_color = None
            update_display()


# =========================================================================
# 기동 구역
# =========================================================================
cv2.namedWindow("AI Personal Color Dashboard")
cv2.setMouseCallback("AI Personal Color Dashboard", on_mouse_click)

update_display()

while True:
    key = cv2.waitKey(1) & 0xFF
    if key == 27:
        break
    elif ord('1') <= key <= ord('6'):
        current_selected_color = int(chr(key))
        update_display()
    elif key == ord('0'):
        current_selected_color = None
        update_display()

cv2.destroyAllWindows()