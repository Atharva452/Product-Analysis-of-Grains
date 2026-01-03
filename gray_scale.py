import cv2
import numpy as np

# Read image
image = cv2.imread(r"C:\Users\HP\Downloads\i1.png")  # Replace with your image
image = cv2.resize(image, (600, 400))

# Convert BGR to HSV
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

# ===== Define HSV Ranges for Colors =====

# Red can appear in two ranges in HSV (wraps around 180°)
lower_red1 = np.array([0, 120, 70])
upper_red1 = np.array([10, 255, 255])
lower_red2 = np.array([170, 120, 70])


upper_red2 = np.array([180, 255, 255])

# Green range
lower_green = np.array([36, 100, 100])
upper_green = np.array([86, 255, 255])

# Blue range
lower_blue = np.array([94, 80, 2])
upper_blue = np.array([126, 255, 255])

# ===== Create Masks =====
mask_red1 = cv2.inRange(hsv, lower_red1, upper_red1)
mask_red2 = cv2.inRange(hsv, lower_red2, upper_red2)
mask_red = mask_red1 + mask_red2  # Combine two red masks

mask_green = cv2.inRange(hsv, lower_green, upper_green)
mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)

# ===== Apply Masks =====
red_result = cv2.bitwise_and(image, image, mask=mask_red)
green_result = cv2.bitwise_and(image, image, mask=mask_green)
blue_result = cv2.bitwise_and(image, image, mask=mask_blue)

# ===== Stack results for display =====
top_row = np.hstack((image, red_result))
bottom_row = np.hstack((green_result, blue_result))
comparison = np.vstack((top_row, bottom_row))

# Display
cv2.imshow("Multi-Color Detection (HSV + Masking)", comparison)
cv2.imshow("Red Mask", mask_red)
cv2.imshow("Green Mask", mask_green)
cv2.imshow("Blue Mask", mask_blue)

cv2.waitKey(0)
cv2.destroyAllWindows()
