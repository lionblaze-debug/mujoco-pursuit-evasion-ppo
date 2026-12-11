from PIL import Image
img = Image.open("desert.png").convert("RGB")
img.save("desert_fixed.png")