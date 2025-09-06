from flask import Flask, request, render_template
import numpy as np
import pickle

app = Flask(__name__)

# Load model
with open('model.pkl', 'rb') as f:
    data = pickle.load(f)
    model = data['model']
    target_names = data['target_names']

@app.route('/', methods=['GET', 'POST'])
def home():
    if request.method == 'POST':
        try:
            # Get data from form as floats
            features = [float(request.form.get(f'feature{i}')) for i in range(1, 5)]
            features = np.array(features).reshape(1, -1)
            
            # Predict
            pred = model.predict(features)[0]
            pred_name = target_names[pred]
            
            return render_template('index.html', prediction=pred_name)
        except Exception as e:
            return render_template('index.html', error=str(e))
    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True)
