import base64
import binascii
import json
from io import BytesIO
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image

model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 2)

# import weights already trained
model.load_state_dict(torch.load('./pneumonia_classifier.pth', map_location=torch.device('cpu'), weights_only=True))
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

class_names = ['NORMAL', 'PNEUMONIA']

def validate_input(job_input):
    '''
    validates the data sent to the server
    '''
    if job_input is None:
        return None, "Please provide an image!"
    
    if isinstance(job_input, str):
        try:
            job_input = json.loads(job_input)
        except json.JSONDecodeError:
            return None, "Invalid JSON format!"

    image_data = job_input.get('image')

    if image_data is None:
        return None, "Please provide an image again!"
    if not isinstance(image_data, str):
        return None, 'Image must be Base64 encoded string!'

    return {'image': image_data}, None

def _response(status, body):
    return {
        'statusCode': status,
        'headers': {'Content-Type': 'application/json'},
        'body': json.dumps(body)
    }

def handler(event, context):
    '''
    handler function for lambda
    '''

    job_input = event.get('body')
    validated_data, error_message = validate_input(job_input)

    if error_message:
        return _response(400, {'error': error_message})

    image_base64 = validated_data['image']

    try:
        image_bytes = base64.b64decode(image_base64)
        image = Image.open(BytesIO(image_bytes)).convert('RGB')
        image = transform(image)
        image = image.unsqueeze(0)

        with torch.no_grad():
            outputs = model(image)
            _, preds = torch.max(outputs, 1)

        predicted_class = class_names[preds.item()]

        return _response(200, {'prediction': predicted_class})
    except binascii.Error:
        return _response(400, {'error': 'Invalid B64 encoding'})
    except IOError:
        return _response(400, {'error': 'Invalid image data'})
    except Exception as e:
        return _response(500, {'error': f'Unexpected error: {str(e)}'})
