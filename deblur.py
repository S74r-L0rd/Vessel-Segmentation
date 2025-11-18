import cv2
import numpy as np
from scipy import signal

# Function for Wiener deconvolution
def wiener_deconvolution(image, kernel_size=7, sigma=2.0, nsr=0.01):
    # Convert image to float32 for processing
    image = image.astype(np.float32) / 255.0
    
    # Create Gaussian kernel (PSF)
    x = np.linspace(-(kernel_size // 2), kernel_size // 2, kernel_size)
    y = np.linspace(-(kernel_size // 2), kernel_size // 2, kernel_size)
    x, y = np.meshgrid(x, y)
    psf = np.exp(-(x**2 + y**2) / (2.0 * sigma**2))
    psf /= psf.sum()  # Normalize
    
    # Apply Wiener deconvolution to each channel
    deblurred = np.zeros_like(image)
    for c in range(image.shape[2]):
        # Perform deconvolution with correct 'noise' parameter
        deblurred[:,:,c] = signal.wiener(image[:,:,c], mysize=psf.shape, noise=nsr)
    
    # Clip and convert back to uint8
    deblurred = np.clip(deblurred * 255.0, 0, 255).astype(np.uint8)
    return deblurred

# Function for unsharp masking
def unsharp_mask(image, kernel_size=5, sigma=1.0, strength=1.5):
    # Apply Gaussian blur
    blurred = cv2.GaussianBlur(image, (kernel_size, kernel_size), sigma)
    # Compute unsharp mask
    sharpened = cv2.addWeighted(image, 1.0 + strength, blurred, -strength, 0)
    return sharpened

# Load image
img = cv2.imread("../TestData/Original_images/0101.tif")
if img is None:
    raise ValueError("Failed to load image: leaf.jpg")

# Optional: Convert to grayscale and resize to match BatchDataReader.py (304x304)
# Uncomment if leaf.jpg is a dataset image like 10301.tif
# img = cv2.imread("leaf.jpg", cv2.IMREAD_GRAYSCALE)
# img = cv2.resize(img, (304, 304), interpolation=cv2.INTER_LINEAR)
# img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)  # Convert to BGR for consistency

# Apply Wiener deconvolution to input image
img_deblurred = wiener_deconvolution(img, kernel_size=7, sigma=2.0, nsr=0.01)
# Alternative: Unsharp masking (uncomment to use instead)
img_deblurred = unsharp_mask(img, kernel_size=5, sigma=1.0, strength=1.5)

# Grayscale
gray = cv2.cvtColor(img_deblurred, cv2.COLOR_BGR2GRAY)

# Canny
canned = cv2.Canny(gray, 0, 100)

# Dilate to close holes in lines
kernel = np.ones((3,3), np.uint8)
mask = cv2.dilate(canned, kernel, iterations=1)

# Find contours
# Using OpenCV 4.x syntax; for OpenCV 3.x, use: _, contours, _ = cv2.findContours(...)
contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

# Find the biggest contour
biggest_cntr = None
biggest_area = 0
for contour in contours:
    area = cv2.contourArea(contour)
    if area > biggest_area:
        biggest_area = area
        biggest_cntr = contour

# Draw contours
crop_mask = np.zeros_like(mask)
cv2.drawContours(crop_mask, [biggest_cntr], -1, (255), -1)

# Opening + median blur to smooth jaggies
crop_mask = cv2.erode(crop_mask, kernel, iterations=5)
crop_mask = cv2.dilate(crop_mask, kernel, iterations=5)
crop_mask = cv2.medianBlur(crop_mask, 21)

# Crop image
crop = np.zeros_like(img)
crop[crop_mask == 255] = img[crop_mask == 255]

# Optional: Apply deblurring to cropped image (uncomment to use)
# crop = wiener_deconvolution(crop, kernel_size=7, sigma=2.0, nsr=0.01)
# Alternative: Unsharp masking on cropped image
# crop = unsharp_mask(crop, kernel_size=5, sigma=1.0, strength=1.5)

# Show
cv2.imshow("Original", img)
cv2.imshow("Deblurred Input", img_deblurred)
cv2.imshow("Gray", gray)
cv2.imshow("Canny", canned)
cv2.imshow("Mask", crop_mask)
cv2.imshow("Cropped", crop)
cv2.waitKey(0)
cv2.destroyAllWindows()