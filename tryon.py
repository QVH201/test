import os
import time
import shutil
from PIL import Image
import google.generativeai as genai


UPLOAD_FOLDER = 'uploads'
OUTPUT_FOLDER = 'results'

# Đảm bảo thư mục tồn tại
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)


def read_api_key_from_file(file_path='api_key.txt'):
    """Đọc API key từ file"""
    try:
        with open(file_path, 'r') as file:
            api_key = file.read().strip()
            return api_key if api_key else None
    except FileNotFoundError:
        print(f"⚠️ Không tìm thấy file {file_path}")
        return None


def virtual_try_on(person_image_path, clothing_image_path, prompt, output_prefix="result", num_results=1):
    """
    Tạo ảnh thử đồ sử dụng Gemini API (chạy trong terminal, không GUI)
    """
    api_key = read_api_key_from_file()
    if not api_key:
        raise Exception("Không tìm thấy API key. Vui lòng tạo file 'api_key.txt' chứa API key của bạn.")

    genai.configure(api_key=api_key)

    # Kiểm tra ảnh đầu vào
    if not os.path.exists(person_image_path):
        raise FileNotFoundError(f"Không tìm thấy ảnh người: {person_image_path}")
    if not os.path.exists(clothing_image_path):
        raise FileNotFoundError(f"Không tìm thấy ảnh quần áo: {clothing_image_path}")

    # Tải ảnh bằng Pillow
    person_img = Image.open(person_image_path)
    clothing_img = Image.open(clothing_image_path)

    # Khởi tạo model
    model = genai.GenerativeModel("gemini-2.0-flash-exp-image-generation")

    results = []

    for i in range(num_results):
        print(f"\n🧵 Bắt đầu tạo ảnh thử đồ {i + 1}/{num_results}...")
        temperature = 0.4 + (i * 0.05)
        generation_config = {
            "response_modalities": ["TEXT", "IMAGE"],
            "temperature": temperature,
            "top_k": 32,
            "top_p": 1,
            "max_output_tokens": 2048,
        }

        # Gọi API Gemini
        response = model.generate_content(
            [prompt, person_img, clothing_img],
            generation_config=generation_config
        )

        # Xử lý kết quả
        result_image_path = None
        for part in response.candidates[0].content.parts:
            if hasattr(part, 'inline_data'):
                result_image_path = os.path.join(OUTPUT_FOLDER, f"{output_prefix}_{i + 1}.png")
                with open(result_image_path, "wb") as f:
                    f.write(part.inline_data.data)
                print(f"✅ Đã lưu ảnh kết quả tại: {result_image_path}")
                results.append(result_image_path)
                break

        if not result_image_path:
            print(f"❌ API không trả về ảnh cho kết quả {i + 1}")

        # Nghỉ 2 giây giữa các request để tránh giới hạn API
        time.sleep(2)

    return results


if __name__ == "__main__":
    # Ví dụ chạy thử
    person_path = input("Nhập đường dẫn ảnh người: ").strip()
    clothing_path = input("Nhập đường dẫn ảnh quần áo: ").strip()
    prompt = input("Nhập prompt mô tả (hoặc để trống dùng mặc định): ").strip()

    if not prompt:
        prompt = ("Generate a high-quality virtual try-on image showing the person wearing "
                  "the clothing from the second image. Preserve facial features, hairstyle, "
                  "skin tone, body proportions, pose, and background.")

    results = virtual_try_on(person_path, clothing_path, prompt, num_results=3)

    print("\n--- Tổng kết ---")
    for r in results:
        print("📸", r)
