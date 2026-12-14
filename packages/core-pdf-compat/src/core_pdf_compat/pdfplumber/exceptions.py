class PdfminerException(Exception):
    def __str__(self) -> str:
        message = super().__str__()
        if not message and self.args and isinstance(self.args[0], BaseException):
            # pdfplumber 0.11.11 names the wrapped exception when it has no message, as
            # PDFPasswordIncorrect has none.
            return type(self.args[0]).__name__
        return message


class MalformedPDFException(Exception):
    pass


__all__ = ("MalformedPDFException", "PdfminerException")
