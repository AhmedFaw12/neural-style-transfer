import torch
from torch import nn
#to get optimizers
import torch.optim as optim
#to resize images convert images to tensor
import torchvision.transforms as transforms
#VGG19
import torchvision.models as models
from torchvision.utils import save_image
# used to open image files.
from PIL import Image
#for some progress bar visualization
from tqdm.autonotebook import tqdm


#model = models.vgg19(pretrained=True).features #pretrained=True : we will not train this model

#features is a sequential container (a list of layers)
#that contains only the convolutional and pooling layers,
#not the classifier (fully connected) part.
#print(model) #features


#class that uses VGG to extract features from your images.
class VGG(nn.Module):
    def __init__(self):
        super(VGG,self).__init__()

        #choose only the required features
        self.chosen_features = ['0', '5', '10', '19', '28']
        # self.model = models.vgg19(pretrained=True).features[:29]#till 28
        #since pretrained = True is deprecated , we used weights
        self.model = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features[:29]#till 28

    def forward(self, x):
        features = []

        #i want image to pass through the layers and get the output of certain layers
        #to put it in my features list
        for layer_num, layer in enumerate(self.model):
            x = layer(x)

            if str(layer_num) in self.chosen_features:
                features.append(x)
        return features

#to get style we need  conv1_1(0), conv2_1(5), conv3_1(10), conv4_1(19), conv5_1(28)
#to get content we need conv5_1(28)


"""Deep learning models (like VGG19, CNNs, Transformers) involve millions of matrix multiplications and convolutions — these are:
    Very slow on CPU (runs sequentially)
    Very fast on GPU (thousands of cores in parallel)
"""
device = "cuda" if torch.cuda.is_available() else "cpu"

"""
The original VGG19 was trained on 224×224 images,
but larger sizes like 356 give more details in the generated image. You could use:
    224: standard for VGG19 (fastest)
    356 or 512: better quality but slower
"""
image_size = 356

#we need all images to have same size and convert into tensor object
"""
transforms is a module from torchvision.transforms.
It's used to define a pipeline of image preprocessing operations
that are applied before feeding images into models like VGG19.

You use transforms.Compose([...]) to combine multiple operations in order.
"""
"""
Normalize the pixel values of each channel:
normalized_pixel = (original - mean) / std
usually for VGG we use:
transforms.Normalize(mean=[0.485, 0.456, 0.406],
             std=[0.229, 0.224, 0.225])

Because VGG19 was trained on images that were normalized
this way — it improves accuracy and makes sure input distributions
match the training distribution.

-Note: since we normalize, we need to de-normalize at the end
"""
image_loader = transforms.Compose(
    [
        transforms.Resize((image_size, image_size)),  # Resize image

        #Converts the image (PIL or NumPy) to a PyTorch tensor and changes shape from [H, W, C] → [C, H, W].
        #Also scales pixel values from 0–255 to 0–1.
        transforms.ToTensor(),   # Convert to tensor (C, H, W)
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ]

)

def load_image(image_name):
    image = Image.open(image_name)# loads an image from disk using PIL.Image
    #image now is PIL object not a tensor yet

    #resize and convert into tensor object
    #.unsqueeze(0) adds a batch size(number of images in one forward pass)(1more dim)
    #[3, 356, 356] → [1, 3, 356, 356]
    #since Neural networks expect input in the shape [batch_size, channels, height, width].
    #batch_size = 1 since it is a single image
    image = image_loader(image).unsqueeze(0)

    return image.to(device)



style_img = load_image("images/style.jpg")
# original_img = load_image("images/annahathaway.png")
original_img = load_image("images/houses.jpg")

# Function to denormalize image for visualization or saving
def denormalize(tensor):
    mean = torch.tensor([0.485, 0.456, 0.406]).to(tensor.device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).to(tensor.device).view(1, 3, 1, 1)
    return tensor * std + mean

"""
#generate noisy image at the beginning
#generated = torch.randn(original_img.shape, device=device, requires_grad=True)
#but using the content image itself converges faster and gives cleaner results
#to save it and make results look more stable
#requires_grad = true because we will train image itself and change its pixels
"""
generated = original_img.clone().requires_grad_(True)

#create our model
#and put in evaluation mode , since we are not training our VGG model
#we are training the generated image itself
model = VGG().to(device).eval() # freeze everything

#hyperparameters
iterations = 6000
learning_rate = 0.001
alpha = 1 #for content loss
beta = 0.01 #how much style do we want in the image

#optimizer to adjust generated image pixels
optimizer = optim.Adam([generated], lr=learning_rate)


#compute original_content_features, style_features
#then calculate gram matrix for style_features
#to help me calculate style loss
#since we will use these variables in training generated image later, we need to
with torch.inference_mode():
    original_image_features = model(original_img)
    orig_content = original_image_features[4]#conv5_1

    style_features = model(style_img)

    # compute Gram matrix for styled image
    gram_style = []
    for style_feature in style_features:
        batch_size, channel, height, width = style_feature.shape
        GS = style_feature.view(channel, height * width).mm(
            style_feature.view(channel, height * width).t()
        )
        gram_style.append(GS)



#training generated image itself
for iteration in tqdm(range(iterations), desc="Iteration"):

    generated_features = model(generated)
    gen_content = generated_features[4] #conv5_1
    # Loss is 0 initially
    style_loss = original_loss = 0

    #content_loss (or original_loss) = mean( (original_features - gen_cont)^2 )
    #content_loss
    original_loss += torch.mean((gen_content - orig_content) ** 2)

    #style loss :
    #we need gram matrix of style_features : summation of : (output of every layer * its transpose)
    #we need gram matrix of generated_feature(style of generated) : summation of : (output of every layer * its transpose)
    #then we perform : mean( (gram of style_features - gram of generated_feature)^2 )
    for gen_feature, GS in zip(generated_features, gram_style):
        batch_size, channel, height, width = gen_feature.shape

        #compute Gram matrix for generated
        #matrix multiply (mm)
        GG = gen_feature.view(channel, height*width).mm(
            gen_feature.view(channel, height*width).t()
        )

        #then calculate the style loss , we took it mean
        style_loss += torch.mean((GG - GS)**2)

    #compute total loss and perform backpropagation and optimization to adjust
    #pixels of the generated image
    total_loss = alpha * original_loss + beta * style_loss
    optimizer.zero_grad()
    total_loss.backward() #calculate gradients of the loss
    optimizer.step() #use this gradient to adjust pixels using optimizer

    #every 200 iterations , a generated image is produced
    if iteration % 200 == 0:
        print(total_loss)
        # save_image(generated, "images/generated.png")
        save_image(denormalize(generated), "images/generated3.png")

"""
# SSIM

1. SSIM stands for Structural Similarity Index Measure.
2. It is a perceptual metric used to measure the similarity between two images, often used to evaluate image quality after transformations like compression, enhancement, or neural style transfer.

## Why use SSIM in your project?
- Since you're enhancing texture while preserving content, you want to:
1. Keep the structure of the original image intact.
2. Enhance textures without destroying content.

- SSIM helps you quantify that:
1. A higher SSIM (close to 1.0) means more similar to the content/original image.
2. Lower SSIM means the structure (content) was distorted.

- SSIM expects images in [0, 1] range. so we need to denormalize the code
"""
#to use ssim:
#pip install torchmetrics
from torchmetrics.functional import structural_similarity_index_measure as ssim

similarity = ssim(denormalize(original_img), denormalize(generated))
print(f"SSIM: {similarity.item():.2f}") #0.57
"""
0.57 because image is distorted a bit because neural style transfer 
introduces a distortion that implies artwork
"""