import PyPDF2
import re
from io import BytesIO


class PDFReader:
    def __init__(self):
        self.raw_text = ""

  
    # Extract text from PDF
    
    def extract_text(self, uploaded_file):
        """
        uploaded_file -> Streamlit uploaded PDF
        returns full text
        """

        try:
            pdf_stream = BytesIO(uploaded_file.read())

            reader = PyPDF2.PdfReader(pdf_stream)

            pages_text = []

            for page in reader.pages:
                text = page.extract_text()

                if text:
                    pages_text.append(text)

            self.raw_text = "\n".join(pages_text)

            return self.raw_text

        except Exception as e:
            print("PDF Error:", e)
            return ""

    
    # Clean PDF text
    
    def clean_pdf_text(self, text):
        text = text.replace("\t", " ")
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    
    # Split into reviews
    
    def split_reviews(self, text):
        """
        Split PDF text into review sentences
        """

        if not text:
            return []

        # split on new line / full stop
        reviews = re.split(r"\n+|[.]", text)

        clean_reviews = []

        for review in reviews:
            review = review.strip()

            if len(review) > 3:
                clean_reviews.append(review)

        return clean_reviews

    
    # Full pipeline
    
    def read_reviews(self, uploaded_file):
        text = self.extract_text(uploaded_file)

        text = self.clean_pdf_text(text)

        reviews = self.split_reviews(text)

        return reviews



# Helper function

def load_pdf_reviews(uploaded_file):
    reader = PDFReader()
    return reader.read_reviews(uploaded_file)



# Test

if __name__ == "__main__":
    print("PDF Reader module ready.")