from pathlib import Path
import time

import cv2
import numpy as np
import streamlit as st
from PIL import Image
from streamlit_image_coordinates import streamlit_image_coordinates

from coin_detector import detect_coins
from diff_detector import detect_differences
from example_answers import load_coin_answers, load_diff_answers


st.set_page_config(page_title="한국 동전과 틀린 그림", layout="wide")
st.title("한국 동전과 틀린 그림")

coin_tab, diff_tab = st.tabs(["동전 합계", "틀린 그림 찾기"])


def decode_image(uploaded_file):
    data = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def coin_counts_editor(initial_counts, key_prefix):
    denominations = ("10", "50", "100", "500")
    values = {}
    for denomination in denominations:
        values[denomination] = st.number_input(
            f"{denomination}원 개수",
            min_value=0,
            max_value=999,
            value=int(initial_counts[denomination]),
            step=1,
            key=f"{key_prefix}_{denomination}",
        )
    return values


with coin_tab:
    source = st.radio("사진 선택", ["예제", "업로드", "카메라"], horizontal=True)

    image = None
    expected_answer = None

    if source == "예제":
        coin_answers = load_coin_answers()
        file_names = [row["file"] for row in coin_answers]
        selected_file = st.selectbox("예제 사진", file_names)
        image_path = Path("sample_images/sample_images/coins") / selected_file
        image = cv2.imread(str(image_path))
        expected_answer = next(row for row in coin_answers if row["file"] == selected_file)

    elif source == "업로드":
        uploaded = st.file_uploader("동전 사진", type=["jpg", "jpeg", "png"])
        if uploaded is not None:
            image = decode_image(uploaded)

    else:
        camera = st.camera_input("동전 사진 촬영")
        if camera is not None:
            image = decode_image(camera)

    if image is not None:
        st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), channels="RGB", width="stretch")
        result = detect_coins(image)

        st.subheader("인식 결과")
        counts = dict(result["counts"])

        with st.expander("동전 종류 수동 수정"):
            manual_key = f"coin_manual_{source}"
            if source == "예제":
                manual_key = f"coin_manual_{source}_{selected_file}"
            counts = coin_counts_editor(counts, manual_key)

        total_won = sum(int(denomination) * count for denomination, count in counts.items())
        st.metric("합계", f"{total_won:,}원")

        for denomination in ("10", "50", "100", "500"):
            st.write(f"{denomination}원: {counts[denomination]}개")

        if expected_answer is not None:
            expected_counts = {
                denomination: expected_answer[f"n_{denomination}"]
                for denomination in ("10", "50", "100", "500")
            }
            if counts == expected_counts and total_won == expected_answer["total_won"]:
                st.success("정답과 일치합니다.")
            else:
                st.error(
                    f"정답과 다릅니다. 정답 합계는 {expected_answer['total_won']:,}원입니다."
                )

with diff_tab:
    diff_answers = load_diff_answers()
    pair_names = [row["pair"] for row in diff_answers]
    selected_pair = st.selectbox("틀린 그림 예제", pair_names, key="diff_pair")

    diff_dir = Path("sample_images/sample_images/diff")
    image_a = cv2.imread(str(diff_dir / f"{selected_pair}_a.png"))
    image_b = cv2.imread(str(diff_dir / f"{selected_pair}_b.png"))

    state_key = f"diff_game_{selected_pair}"
    if state_key not in st.session_state:
        st.session_state[state_key] = {
            "started_at": time.time(),
            "matched": set(),
            "wrong_count": 0,
        }
    game = st.session_state[state_key]

    elapsed = time.time() - game["started_at"]
    remaining = max(0, int(60 - elapsed))

    col_timer, col_reset = st.columns([4, 1])
    col_timer.metric("남은 시간", f"{remaining}초")
    if col_reset.button("다시 시작", key=f"reset_{selected_pair}"):
        game.update({"started_at": time.time(), "matched": set(), "wrong_count": 0})
        st.rerun()

    targets = detect_differences(image_a, image_b)

    marked_b = image_b.copy()
    for index, (x_coord, y_coord, width, height) in enumerate(targets):
        if index in game["matched"]:
            cv2.rectangle(
                marked_b,
                (x_coord, y_coord),
                (x_coord + width, y_coord + height),
                (0, 220, 0),
                4,
            )

    st.write("두 사진을 비교하고 아래 오른쪽 사진에서 차이를 클릭하세요.")
    left_column, right_column = st.columns(2)
    with left_column:
        st.subheader("A 사진")
        st.image(cv2.cvtColor(image_a, cv2.COLOR_BGR2RGB), width="stretch")
    with right_column:
        st.subheader("B 사진")
        pil_b = Image.fromarray(cv2.cvtColor(marked_b, cv2.COLOR_BGR2RGB))
        click = streamlit_image_coordinates(pil_b, key=f"diff_click_{selected_pair}")

    if remaining == 0:
        st.error("시간이 종료됐습니다. 다시 시작 버튼을 누르세요.")
    elif click is not None:
        click_x = int(click["x"])
        click_y = int(click["y"])
        matched_index = None

        for index, (x_coord, y_coord, width, height) in enumerate(targets):
            if index in game["matched"]:
                continue
            center_x = x_coord + width / 2
            center_y = y_coord + height / 2
            radius = max(width, height) / 2 + 24
            if (click_x - center_x) ** 2 + (click_y - center_y) ** 2 <= radius ** 2:
                matched_index = index
                break

        if matched_index is not None:
            game["matched"].add(matched_index)
            st.success("정답입니다.")
            st.rerun()
        else:
            game["wrong_count"] += 1
            st.warning("틀렸습니다. 다른 위치를 클릭하세요.")

    st.write(f"맞은 차이: {len(game['matched'])} / {len(targets)}")
    st.write(f"틀린 클릭: {game['wrong_count']}회")

    if len(game["matched"]) == len(targets):
        st.success("모든 차이를 찾았습니다!")
