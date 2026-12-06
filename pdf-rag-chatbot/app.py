
from pypdf import PdfReader

# Read the PDF file
reader = PdfReader("sample.pdf")

# Extract text from all pages
text = ""

for page in reader.pages:
    text += page.extract_text() or ""

# Display extracted text
print("PDF Text:")
print(text)

