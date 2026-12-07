"""Supplier cart plugin (SYNTHETIC test artefact for CodeSense, not part of InvenTree).

Written the way the first example in docs/docs/plugins/mixins/urls.md suggests.
"""
from django.urls import re_path

from plugin import InvenTreePlugin
from plugin.mixins import UrlsMixin


class SupplierCartPlugin(UrlsMixin, InvenTreePlugin):
    """Lets a user transfer a purchase order into a supplier's web shop cart."""

    NAME = 'SupplierCart'
    SLUG = 'suppliercart'
    TITLE = 'Supplier cart transfer'

    def transfer_cart(self, request, pk):
        """Send the lines of purchase order `pk` to the supplier cart."""
        from django.http import JsonResponse

        return JsonResponse({'order': pk, 'status': 'queued'})

    URLS = [
        re_path(r'transfercart/(?P<pk>\d+)/', self.transfer_cart, name='transfer-cart'),
    ]
