"""Flask web interface."""
from flask import Flask, request, render_template_string
from predict import predict
app = Flask(__name__)

@app.route("/", methods=["GET","POST"])
def index():
    result = None
    if request.method == "POST" and request.files.get("image"):
        request.files["image"].save("/tmp/upload.png")
        result = predict("/tmp/upload.png")
    return render_template_string('<h1>Digit Classifier</h1><form method=post enctype=multipart/form-data><input type=file name=image><button>Classify</button></form>{% if result %}<h2>{{ result }}</h2>{% endif %}', result=result)

if __name__ == "__main__":
    app.run(debug=True, port=5000)
