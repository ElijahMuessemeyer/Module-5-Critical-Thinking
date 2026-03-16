import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def main():
    print("MODULE 5 CRITICAL THINKING OPTION 2")
    print("Morphological Operations for Handwritten Text Enhancement\n")

    image_path = BASE_DIR / "Sticky Note.jpg"

    image = cv2.imread(str(image_path))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    kernel_small = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    kernel_medium = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

    dilation = cv2.dilate(binary, kernel_medium, iterations=1)
    erosion = cv2.erode(binary, kernel_small, iterations=1)
    opening = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_small)
    closing = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_medium)

    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_small)
    enhanced = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel_medium)

    fig, axes = plt.subplots(2, 4, figsize=(18, 10))

    axes[0, 0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title('Original Sticky Note')
    axes[0, 0].axis('off')

    axes[0, 1].imshow(binary, cmap='gray')
    axes[0, 1].set_title('Binary Image')
    axes[0, 1].axis('off')

    axes[0, 2].imshow(dilation, cmap='gray')
    axes[0, 2].set_title('Dilation (3x3)')
    axes[0, 2].axis('off')

    axes[0, 3].imshow(erosion, cmap='gray')
    axes[0, 3].set_title('Erosion (2x2)')
    axes[0, 3].axis('off')

    axes[1, 0].imshow(opening, cmap='gray')
    axes[1, 0].set_title('Opening (2x2)')
    axes[1, 0].axis('off')

    axes[1, 1].imshow(closing, cmap='gray')
    axes[1, 1].set_title('Closing (3x3)')
    axes[1, 1].axis('off')

    axes[1, 2].imshow(enhanced, cmap='gray')
    axes[1, 2].set_title('Combined: Open+Close')
    axes[1, 2].axis('off')

    axes[1, 3].axis('off')

    plt.suptitle('Morphological Operations on Handwritten Text', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(BASE_DIR / 'morphology_results.png', dpi=300, bbox_inches='tight')
    print("Results saved as 'morphology_results.png'\n")
    plt.close()


if __name__ == "__main__":
    main()
