import os

from django.conf import settings
from django.shortcuts import render

from ml_model.predict import predict_heart_disease


# -----------------------------
# HOME PAGE
# -----------------------------
def home(request):
    return render(
        request,
        "home.html"
    )


# -----------------------------
# ABOUT / MODEL PAGE
# -----------------------------
def about(request):

    evaluation_path = os.path.join(
        settings.BASE_DIR,
        "ml_model",
        "evaluation.txt"
    )

    evaluation = ""

    # Check whether evaluation.txt exists
    if os.path.exists(evaluation_path):

        try:

            with open(
                evaluation_path,
                "r",
                encoding="utf-8"
            ) as file:

                evaluation = file.read()

        except Exception as e:

            evaluation = (
                f"Unable to read evaluation results: {str(e)}"
            )

    else:

        evaluation = (
            "Model evaluation results are not available yet. "
            "Run ml_model/evaluate.py first."
        )

    return render(
        request,
        "about.html",
        {
            "evaluation": evaluation
        }
    )


# -----------------------------
# HEART DISEASE PREDICTION
# -----------------------------
def prediction(request):

    # -------------------------
    # GET REQUEST
    # -------------------------
    if request.method == "GET":

        return render(
            request,
            "prediction.html"
        )


    # -------------------------
    # POST REQUEST
    # -------------------------
    if request.method == "POST":

        try:

            # -----------------------------
            # Collect form data
            # -----------------------------
            data = {

                "age": float(
                    request.POST.get("age")
                ),

                "sex": float(
                    request.POST.get("sex")
                ),

                "cp": float(
                    request.POST.get("cp")
                ),

                "trestbps": float(
                    request.POST.get("trestbps")
                ),

                "chol": float(
                    request.POST.get("chol")
                ),

                "fbs": float(
                    request.POST.get("fbs")
                ),

                "restecg": float(
                    request.POST.get("restecg")
                ),

                "thalach": float(
                    request.POST.get("thalach")
                ),

                "exang": float(
                    request.POST.get("exang")
                ),

                "oldpeak": float(
                    request.POST.get("oldpeak")
                ),

                "slope": float(
                    request.POST.get("slope")
                ),

                "ca": float(
                    request.POST.get("ca")
                ),

                "thal": float(
                    request.POST.get("thal")
                ),

            }


            # -----------------------------
            # Run ML prediction
            # -----------------------------
            result, probability = (
                predict_heart_disease(data)
            )


            # -----------------------------
            # Convert prediction to text
            # -----------------------------
            if result == 1:

                prediction_text = (
                    "Heart Disease Detected"
                )

            else:

                prediction_text = (
                    "No Heart Disease Detected"
                )


            # -----------------------------
            # Convert probability
            # -----------------------------
            probability_percent = None

            if probability is not None:

                probability_percent = round(
                    probability * 100,
                    2
                )


            # -----------------------------
            # Show result page
            # -----------------------------
            return render(
                request,
                "result.html",
                {
                    "prediction": prediction_text,

                    "result": result,

                    "probability": probability_percent,
                }
            )


        except Exception as e:

            # -----------------------------
            # Show error on prediction page
            # -----------------------------
            return render(
                request,
                "prediction.html",
                {
                    "error": (
                        f"Prediction error: {str(e)}"
                    )
                }
            )


    # -----------------------------
    # Fallback
    # -----------------------------
    return render(
        request,
        "prediction.html"
    )