from PIL import Image

TARGET_SIZE = (512, 512)


def text_to_bits(text):
    return ''.join(f'{ord(c):08b}' for c in text)


def resize_to_512(image: Image.Image) -> Image.Image:
    if image.size != TARGET_SIZE:
        image = image.resize(TARGET_SIZE, Image.BILINEAR)
    return image


def embed_lsb_rgb(
        input_image_path,
        output_image_path,
        secret_message
):
    image = Image.open(input_image_path).convert("RGB")

    image = resize_to_512(image)

    image.save(output_image_path)


if __name__ == "__main__":
    embed_lsb_rgb(
        input_image_path="flag.jpg",
        output_image_path="flag.png",
        secret_message="LSB STEGANOGRAPHY TEST"
    )
