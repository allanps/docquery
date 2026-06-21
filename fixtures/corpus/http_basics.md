# HTTP Basics

HTTP is the protocol that web browsers and servers use to exchange documents.
A client sends a request and the server returns a response. Each response
carries a status code that summarizes the outcome.

A 200 status code means OK: the request succeeded and the body contains the
result. A 404 status code means Not Found: the server has no resource at the
requested path. A 500 status code means Internal Server Error: something failed
on the server while handling the request.

HTTP methods describe the intended action. GET retrieves a resource without
changing it. POST submits data to create or modify a resource. DELETE removes a
resource.

HTTPS is HTTP layered over TLS encryption. It protects requests and responses
from eavesdropping and tampering, and it is now the default for most websites.
