#include <stdio.h>

int main(void)
{
    // Open the two files for reading binary data.
    FILE *imageFile = fopen("mnist/train-images.idx3-ubyte", "rb");
    FILE *labelFile = fopen("mnist/train-labels.idx1-ubyte", "rb");
    if (imageFile == NULL || labelFile == NULL)
    {
        printf("Could not open the files.\n");
        printf("Check the filenames and run from digit_recognizer.\n");

        if (imageFile != NULL)
            fclose(imageFile);

        if (labelFile != NULL)
            fclose(labelFile);

        return 1;
    }

    // Standard MNIST files start with information about their contents.
    // Skip those headers to reach the first image and label.
    if (fseek(imageFile, 16, SEEK_SET) != 0 ||
        fseek(labelFile, 8, SEEK_SET) != 0)
    {
        printf("Could not move past the file headers.\n");
        fclose(imageFile);
        fclose(labelFile);
        return 1;
    }

    unsigned char pixels[784];
    unsigned char label;

    // Read one 28 x 28 picture and its answer.
    size_t pixelsRead = fread(pixels, 1, 784, imageFile);
    size_t labelsRead = fread(&label, 1, 1, labelFile);

    fclose(imageFile);
    fclose(labelFile);

    if (pixelsRead != 784 || labelsRead != 1)
    {
        printf("Could not read a complete picture and label.\n");
        return 1;
    }

    printf("Correct digit: %u\n\n", (unsigned int)label);

    // Display a black-and-white version.
    for (int row = 0; row < 28; row++)
    {
        for (int col = 0; col < 28; col++)
        {
            int index = row * 28 + col;

            if (pixels[index] >= 128)
                printf("##");
            else
                printf("  ");
        }

        printf("\n");
    }

    return 0;
}