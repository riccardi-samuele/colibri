// Report subgroup tile shapes without creating a logical device or allocating model buffers.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

static int inspect(VkPhysicalDevice device, PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR query) {
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(device, &props);
    puts(props.deviceName);
    uint32_t count = 0;
    if (vkEnumerateDeviceExtensionProperties(device, NULL, &count, NULL) != VK_SUCCESS) return 1;
    VkExtensionProperties *extensions = calloc(count, sizeof(*extensions));
    if (!extensions) return 1;
    VkResult listed = vkEnumerateDeviceExtensionProperties(device, NULL, &count, extensions);
    int supported = 0;
    if (listed == VK_SUCCESS) {
        for (uint32_t i = 0; i < count; ++i)
            supported |= !strcmp(extensions[i].extensionName, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    }
    free(extensions);
    if (listed != VK_SUCCESS) return 1;
    if (!supported) {
        puts("VK_KHR_cooperative_matrix unavailable");
        return 0;
    }
    if (query(device, &count, NULL) != VK_SUCCESS) return 1;
    if (!count) {
        puts("No tiles reported");
        return 0;
    }
    VkCooperativeMatrixPropertiesKHR *tiles = calloc(count, sizeof(*tiles));
    if (!tiles) return 1;
    for (uint32_t i = 0; i < count; ++i)
        tiles[i].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
    VkResult status = query(device, &count, tiles);
    if (status == VK_SUCCESS) {
        for (uint32_t i = 0; i < count; ++i) {
            VkCooperativeMatrixPropertiesKHR t = tiles[i];
            printf("%ux%ux%u A=%d B=%d C=%d result=%d scope=%d sat=%u\n",
                   t.MSize, t.NSize, t.KSize, t.AType, t.BType, t.CType,
                   t.ResultType, t.scope, t.saturatingAccumulation);
        }
    }
    free(tiles);
    return status != VK_SUCCESS;
}

int main(void) {
    VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
                             .apiVersion = VK_API_VERSION_1_2};
    VkInstanceCreateInfo info = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
                                 .pApplicationInfo = &app};
    VkInstance instance;
    if (vkCreateInstance(&info, NULL, &instance) != VK_SUCCESS) return 1;
    PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR query =
        (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)
        vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
    uint32_t count = 0;
    int failed = 0;
    int found = 0;
    if (!query || vkEnumeratePhysicalDevices(instance, &count, NULL) != VK_SUCCESS || !count) {
        fprintf(stderr, "No cooperative matrix query or no devices available\n");
        failed = 1;
    } else {
        VkPhysicalDevice *devices = calloc(count, sizeof(*devices));
        if (!devices || vkEnumeratePhysicalDevices(instance, &count, devices) != VK_SUCCESS) {
            failed = 1;
        } else {
            for (uint32_t i = 0; i < count; ++i) {
                VkPhysicalDeviceProperties props;
                vkGetPhysicalDeviceProperties(devices[i], &props);
                if (props.vendorID == 0x8086) {
                    found = 1;
                    failed |= inspect(devices[i], query);
                }
            }
        }
        free(devices);
    }
    vkDestroyInstance(instance, NULL);
    if (!found) fprintf(stderr, "No Intel device inspected\n");
    return failed || !found;
}
