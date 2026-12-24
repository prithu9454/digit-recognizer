#include <stdio.h>

#define PIXELS 784
#define DIGITS 10
#define EPOCHS 3

// Read a four-byte integer from an MNIST file header.
int readHeaderNumber(FILE *file, unsigned int *number)
{
    unsigned char bytes[4];

    if (fread(bytes, 1, 4, file) != 4)
        return 0;

    *number = ((unsigned int)bytes[0] << 24)
            | ((unsigned int)bytes[1] << 16)
            | ((unsigned int)bytes[2] << 8)
            |  (unsigned int)bytes[3];

    return 1;
}

int main(void)
{
    FILE *imageFile = fopen("mnist/train-images.idx3-ubyte", "rb");
    FILE *labelFile = fopen("mnist/train-labels.idx1-ubyte", "rb");

    if (imageFile == NULL || labelFile == NULL)
    {
        printf("Could not open the training files.\n");

        if (imageFile != NULL)
            fclose(imageFile);

        if (labelFile != NULL)
            fclose(labelFile);

        return 1;
    }

    unsigned int imageMagic, labelMagic;
    unsigned int imageCount, labelCount;
    unsigned int rows, cols;

    // Read and check the file headers.
    int headersOK =
        readHeaderNumber(imageFile, &imageMagic) &&
        readHeaderNumber(imageFile, &imageCount) &&
        readHeaderNumber(imageFile, &rows) &&
        readHeaderNumber(imageFile, &cols) &&
        readHeaderNumber(labelFile, &labelMagic) &&
        readHeaderNumber(labelFile, &labelCount);

    if (!headersOK ||
        imageMagic != 2051 || labelMagic != 2049 ||
        rows != 28 || cols != 28 ||
        imageCount == 0 || imageCount != labelCount)
    {
        printf("Invalid MNIST files or mismatched image/label counts.\n");
        fclose(imageFile);
        fclose(labelFile);
        return 1;
    }

    // Ten sets of weights, initially all zero.
    float weights[DIGITS][PIXELS] = {0};

    // Each output also has an adjustable starting offset.
    float biases[DIGITS] = {0};

    float learningRate = 0.001f;

    unsigned char pixels[PIXELS];
    unsigned char label;
    float inputs[PIXELS];
    float scores[DIGITS];

    // Load the learning saved from our previous run.
FILE *savedModel = fopen("digit_model.bin", "rb");

if (savedModel == NULL)
{
    printf("Could not open digit_model.bin.\n");
    fclose(imageFile);
    fclose(labelFile);
    return 1;
}

size_t weightsRead = fread(
    weights, sizeof(float), DIGITS * PIXELS, savedModel
);

size_t biasesRead = fread(
    biases, sizeof(float), DIGITS, savedModel
);

fclose(savedModel);

if (weightsRead != DIGITS * PIXELS ||
    biasesRead != DIGITS)
{
    printf("The saved model is incomplete or has the wrong format.\n");
    fclose(imageFile);
    fclose(labelFile);
    return 1;
}

printf("Loaded previous learning. Continuing training...\n");

    for (int epoch = 0; epoch < EPOCHS; epoch++)
    {
        // Return to the first picture and label for each epoch.
        if (fseek(imageFile, 16, SEEK_SET) != 0 ||
            fseek(labelFile, 8, SEEK_SET) != 0)
        {
            printf("Could not return to the start of the data.\n");
            fclose(imageFile);
            fclose(labelFile);
            return 1;
        }

        unsigned int correct = 0;

        for (unsigned int example = 0; example < imageCount; example++)
        {
            // 1. Read one picture and its correct answer.
            size_t pixelsRead = fread(pixels, 1, PIXELS, imageFile);
            size_t labelsRead = fread(&label, 1, 1, labelFile);

            if (pixelsRead != PIXELS ||
                labelsRead != 1 ||
                label >= DIGITS)
            {
                printf("Invalid or incomplete example %u.\n", example + 1);
                fclose(imageFile);
                fclose(labelFile);
                return 1;
            }

            // 2. Convert grayscale pixels to black or white.
            for (int i = 0; i < PIXELS; i++)
            {
                inputs[i] = (pixels[i] >= 128) ? 1.0f : 0.0f;
            }

            // 3. Calculate one score for each possible digit.
            for (int digit = 0; digit < DIGITS; digit++)
            {
                scores[digit] = biases[digit];

                for (int i = 0; i < PIXELS; i++)
                {
                    scores[digit] += inputs[i] * weights[digit][i];
                }
            }

            // 4. The highest-scoring digit is our prediction.
            int prediction = 0;

            for (int digit = 1; digit < DIGITS; digit++)
            {
                if (scores[digit] > scores[prediction])
                {
                    prediction = digit;
                }
            }

            if (prediction == label)
            {
                correct++;
            }

            // 5. Train each output using its own target and error.
            for (int digit = 0; digit < DIGITS; digit++)
            {
                float target = (digit == label) ? 1.0f : 0.0f;
                float error = target - scores[digit];

                for (int i = 0; i < PIXELS; i++)
                {
                    weights[digit][i] += learningRate
                                      * error
                                      * inputs[i];
                }

                biases[digit] += learningRate * error;
            }

            if ((example + 1) % 10000 == 0)
            {
                printf("Epoch %d: processed %u / %u pictures\n",
                       epoch + 1, example + 1, imageCount);
            }
        }

        printf("Epoch %d: accuracy during training = %.2f%%\n\n",
               epoch + 1, 100.0 * correct / imageCount);
    }

    fclose(imageFile);
    fclose(labelFile);

   printf("Training finished.\n");

// Open a file for writing the learned numbers.
FILE *modelFile = fopen("digit_model.bin", "wb");

if (modelFile == NULL)
{
    printf("Could not create the model file.\n");
    return 1;
}

// Save every weight and every bias.
size_t weightsSaved = fwrite(
    weights, sizeof(float), DIGITS * PIXELS, modelFile
);

size_t biasesSaved = fwrite(
    biases, sizeof(float), DIGITS, modelFile
);

int closeResult = fclose(modelFile);

if (weightsSaved != DIGITS * PIXELS ||
    biasesSaved != DIGITS ||
    closeResult != 0)
{
    printf("Saving failed. The model file may be incomplete.\n");
    return 1;
}

printf("Saved weights and biases to digit_model.bin\n");

return 0;
    return 0;
}