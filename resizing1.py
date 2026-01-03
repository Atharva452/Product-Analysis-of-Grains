import os
from PIL import Image
from tqdm import tqdm # Provides a progress bar

def resize_images(input_dir, output_dir, target_size=(1024, 1024)):
    """
    Resizes all images in input_dir and saves them to output_dir.
    target_size: (width, height)
    """
    # Create output directory if it doesn't exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created directory: {output_dir}")

    # Supported image extensions
    valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')

    # List all files
    files = [f for f in os.listdir(input_dir) if f.lower().endswith(valid_extensions)]
    
    print(f"Found {len(files)} images. Starting resize to {target_size}...")

    for filename in tqdm(files):
        try:
            img_path = os.path.join(input_dir, filename)
            with Image.open(img_path) as img:
                # Use Image.LANCZOS for high-quality downsampling of photos
                # For masks, you should use Image.NEAREST (see note below)
                resized_img = img.resize(target_size, Image.LANCZOS)
                
                # Save to output directory
                save_path = os.path.join(output_dir, filename)
                resized_img.save(save_path, quality=95)
        except Exception as e:
            print(f"Error processing {filename}: {e}")

    print("Done!")

# --- SETTINGS ---
# Update these paths to your folders
MY_INPUT_DIR = r"A:\stone img"
MY_OUTPUT_DIR = r"A:\stone resize"
RESOLUTION = (1024, 1024) # Set your desired (Width, Height)

if __name__ == "__main__":
    resize_images(MY_INPUT_DIR, MY_OUTPUT_DIR, RESOLUTION)






