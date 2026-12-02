
###########################################
# !! THIS CODE WAS MODIFIED FROM CHATGPT !!
#    ASIDE FROM VARIABLES BEING SWAPPED, 
#    IT WAS NOT WRITTEN DIRECTLY BY ME.
#    The code it gave me originally is commented out at the bottom of the script.
#    - Josh
#
# Additional notes:
# - Keep api key, workspace, and project values the same. I
#   created a fork of the dataset to download from directly
#
# - Specified in README, but make sure that this is ran from the
#   "...\CS_547_RHCNet_baldwijr1_liangs2_winkenj\" directory as:  
#    python tools\load_uwv_data.py
# - For version of Roboflow compatible with Python 3.8, run these commands:
#   python -m pip install pillow-avif-plugin==1.4.6
#   pip install roboflow
###########################################

from roboflow import Roboflow

rf = Roboflow(api_key="YCvYhwSRIeKxzcAYOQKJ") #<< roboflow api
                                              #   key from my account
project = rf.workspace("joshbaldwin737-gmail-com").project("underwater-qoqz8-gpecv")

version = project.version(1)

# Downloads to data folder
dataset = version.download(
    "coco-mmdetection", # << format used in original test run
    location="./data/uw_vision/"
)


'''
ChatGPT output:
from roboflow import Roboflow

# Connect to Roboflow
rf = Roboflow(api_key="YOUR_API_KEY")

# Select your project
project = rf.workspace("YOUR_WORKSPACE").project("YOUR_PROJECT")

# Select dataset version
version = project.version(1)

# Download directly to your desired directory
dataset = version.download(
    "yolov8",
    location="/home/user/datasets/my_dataset"
)

print("Dataset downloaded!")


It also provided this command shown above:
python -m pip install pillow-avif-plugin==1.4.6
'''
